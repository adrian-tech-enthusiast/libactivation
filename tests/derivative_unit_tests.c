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
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <gradient_check.h>
#include <parameter.h>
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
   * @var activation_function value.
   */
  activation_function value;

  /**
   * Its derivative.
   *
   * @var activation_function derivative.
   */
  activation_function derivative;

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
 * Give the value or the derivative of a function at one input, in one precision.
 *
 * @param const struct derived_function *function
 *   The function.
 * @param double x
 *   The input.
 *
 * @return double
 *   The number.
 */
typedef double (*precision_function)(const struct derived_function *function, double x);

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
   * Gives the value of a function.
   *
   * @var precision_function value.
   */
  precision_function value;

  /**
   * Gives its derivative.
   *
   * @var precision_function derivative.
   */
  precision_function derivative;

  /**
   * How far an input is moved.
   *
   * @var double step.
   */
  double step;

  /**
   * The error of a right derivative is below it, as a part of the largest slope.
   *
   * @var double error_limit.
   */
  double error_limit;
};

/**
 * Give the value of a function for double.
 *
 * @param const struct derived_function *function
 *   The function.
 * @param double x
 *   The input.
 *
 * @return double
 *   The value.
 */
static double give_value(const struct derived_function *function, double x) {
  return function->value(x);
}

/**
 * Give the derivative of a function for double.
 *
 * @param const struct derived_function *function
 *   The function.
 * @param double x
 *   The input.
 *
 * @return double
 *   The derivative.
 */
static double give_derivative(const struct derived_function *function, double x) {
  return function->derivative(x);
}

/**
 * Give the value of a function for float.
 *
 * @param const struct derived_function *function
 *   The function.
 * @param double x
 *   The input.
 *
 * @return double
 *   The value.
 */
static double give_valuef(const struct derived_function *function, double x) {
  float value = function->valuef((float)x);
  return (double)value;
}

/**
 * Give the derivative of a function for float.
 *
 * @param const struct derived_function *function
 *   The function.
 * @param double x
 *   The input.
 *
 * @return double
 *   The derivative.
 */
static double give_derivativef(const struct derived_function *function, double x) {
  float derivative = function->derivativef((float)x);
  return (double)derivative;
}

/**
 * Give the value of a function for long double.
 *
 * @param const struct derived_function *function
 *   The function.
 * @param double x
 *   The input.
 *
 * @return double
 *   The value.
 */
static double give_valuel(const struct derived_function *function, double x) {
  long double value = function->valuel((long double)x);
  return (double)value;
}

/**
 * Give the derivative of a function for long double.
 *
 * @param const struct derived_function *function
 *   The function.
 * @param double x
 *   The input.
 *
 * @return double
 *   The derivative.
 */
static double give_derivativel(const struct derived_function *function, double x) {
  long double derivative = function->derivativel((long double)x);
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
  {"", give_value, give_derivative, 2e-3, 1e-10},
  {"f", give_valuef, give_derivativef, 0.05, 1e-4},
  {"l", give_valuel, give_derivativel, 2e-3, 1e-10},
};

/**
 * A function in one precision, and all its inputs.
 */
struct input_case {

  /**
   * The function.
   *
   * @var const struct derived_function *function.
   */
  const struct derived_function *function;

  /**
   * The precision.
   *
   * @var const struct slope_precision *precision.
   */
  const struct slope_precision *precision;

  /**
   * The inputs, which gradient_check_block() moves.
   *
   * @var double inputs[INPUT_COUNT].
   */
  double inputs[INPUT_COUNT];
};

/**
 * Add up the values of a function at all inputs. The slope of the sum for one input is the slope of
 * the function there.
 *
 * @param void *context
 *   The struct input_case.
 *
 * @return double
 *   The sum.
 */
static double add_up_values(void *context) {
  const struct input_case *test = context;
  double sum = 0.0;
  for (size_t i = 0; i < INPUT_COUNT; i++) {
    sum += test->precision->value(test->function, test->inputs[i]);
  }
  return sum;
}

/**
 * Compare a derivative with the slope of its function at every input, in one precision.
 *
 * @param const struct derived_function *function
 *   The function.
 * @param const struct slope_precision *precision
 *   The precision.
 *
 * @return size_t
 *   The number of failures.
 */
static size_t check_slopes(const struct derived_function *function, const struct slope_precision *precision) {
  struct input_case test = {.function = function, .precision = precision};
  double derivatives[INPUT_COUNT];
  for (int i = 0; i < INPUT_COUNT; i++) {
    test.inputs[i] = (i - INPUT_LIMIT) / INPUTS_PER_UNIT;
    derivatives[i] = precision->derivative(function, test.inputs[i]);
  }
  const struct parameter_block block = {.values = test.inputs, .gradient = derivatives, .count = INPUT_COUNT};
  const struct gradient_check_loss loss = {.calculate = add_up_values, .context = &test, .formula = GRADIENT_CHECK_FOUR_LOSSES, .step = precision->step, .error_limit = precision->error_limit};
  struct gradient_check_result result;
  enum gradient_check_status status = gradient_check_block(&block, &loss, &result);
  const char *sentence = gradient_check_status_text(status);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s%s()", function->name, precision->suffix); // The room is enough for each name.
  size_t failure_count = unit_test_text(name, sentence, "The gradient is right.");
  return failure_count + unit_test_report(name, "each input is compared", result.value_count == INPUT_COUNT);
}

/**
 * An output of the sigmoid or of tanh, and the derivatives there. All three numbers are exact in
 * every precision.
 */
struct output_case {

  /**
   * What is special about it.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The output.
   *
   * @var double output.
   */
  double output;

  /**
   * The derivative of the sigmoid whose output this is.
   *
   * @var double of_sigmoid.
   */
  double of_sigmoid;

  /**
   * The derivative of tanh whose output this is.
   *
   * @var double of_tanh.
   */
  double of_tanh;
};

/**
 * The outputs. A sigmoid gives none below 0, but the formula has a value there too.
 */
static const struct output_case output_cases[] = {
  {"an output of 0", 0.0, 0.0, 1.0},
  {"an output of 0.25", 0.25, 0.1875, 0.9375},
  {"an output of 0.5", 0.5, 0.25, 0.75},
  {"an output of -0.75", -0.75, -1.3125, 0.4375},
  {"an output of 1, where the derivative is lost", 1.0, 0.0, 0.0},
  {"an output of NaN", (double)NAN, (double)NAN, (double)NAN},
};

/**
 * Give the derivatives out of known outputs, in the three precisions.
 *
 * @return size_t
 *   The number of failures.
 */
static size_t check_known_outputs(void) {
  size_t failure_count = 0;
  for (size_t i = 0; i < sizeof(output_cases) / sizeof(output_cases[0]); i++) {
    const struct output_case *test = &output_cases[i];
    double of_sigmoid = activation_sigmoid_derivative_from_output(test->output);
    double of_tanh = activation_tanh_derivative_from_output(test->output);
    bool is_right = unit_test_is_same_number(of_sigmoid, test->of_sigmoid) && unit_test_is_same_number(of_tanh, test->of_tanh);
    failure_count += unit_test_report("the derivatives out of an output, for double", test->name, is_right);
    float of_sigmoidf = activation_sigmoid_derivative_from_outputf((float)test->output);
    float of_tanhf = activation_tanh_derivative_from_outputf((float)test->output);
    bool is_rightf = unit_test_is_same_number((double)of_sigmoidf, test->of_sigmoid) && unit_test_is_same_number((double)of_tanhf, test->of_tanh);
    failure_count += unit_test_report("the derivatives out of an output, for float", test->name, is_rightf);
    long double of_sigmoidl = activation_sigmoid_derivative_from_outputl((long double)test->output);
    long double of_tanhl = activation_tanh_derivative_from_outputl((long double)test->output);
    bool is_rightl = unit_test_is_same_number((double)of_sigmoidl, test->of_sigmoid) && unit_test_is_same_number((double)of_tanhl, test->of_tanh);
    failure_count += unit_test_report("the derivatives out of an output, for long double", test->name, is_rightl);
  }
  return failure_count;
}

/**
 * Tell whether a long double has more digits than a double here. The compiler alone doesn't know
 * it: Valgrind calculates a long double with the digits of a double.
 *
 * @return bool
 *   true when it has.
 */
static bool has_long_digits(void) {
  long double one = strtold("1", NULL); // So that the program calculates, and not the compiler.
  return one + 0x1p-60L != one;
}

/**
 * Give the derivatives for long double where a double loses them: the output 1 - 2^-60 is 1 for a
 * double, and the square of 2^-30 is too small for it beside 1. All results are exact.
 *
 * @return size_t
 *   The number of failures. 0 where a long double has the digits of a double.
 */
static size_t check_long_outputs(void) {
  if (!has_long_digits()) {
    return 0;
  }
  long double of_sigmoid = activation_sigmoid_derivative_from_outputl(1 - 0x1p-60L);
  long double of_tanh = activation_tanh_derivative_from_outputl(1 - 0x1p-60L);
  bool is_right = (of_sigmoid == 0x1p-60L - 0x1p-120L && of_tanh == 0x1p-59L);
  size_t failure_count = unit_test_report("the derivatives out of an output, for long double", "an output right below 1", is_right);
  of_sigmoid = activation_sigmoid_derivative_from_outputl(0x1p-30L);
  of_tanh = activation_tanh_derivative_from_outputl(0x1p-30L);
  is_right = (of_sigmoid == 0x1p-30L - 0x1p-60L && of_tanh == 1 - 0x1p-60L);
  return failure_count + unit_test_report("the derivatives out of an output, for long double", "a small output", is_right);
}

/**
 * Move the input of a function for long double by a step that a double can't hold. The result has
 * to move with it, as much as the slope says. It stays when something on the way is a double.
 *
 * @param const char *name
 *   The name of the function, for the line of the check.
 * @param long_double_function function
 *   The function.
 *
 * @return size_t
 *   The number of failures. 0 where a long double has the digits of a double.
 */
static size_t check_small_step(const char *name, long_double_function function) {
  if (!has_long_digits()) {
    return 0;
  }
  long double here = function(0.75L);
  long double small_step = function(0.75L + 0x1p-55L) - here;
  long double large_step = function(0.75L + 0x1p-20L) - here;
  long double difference = (small_step * 0x1p+55L) - (large_step * 0x1p+20L);
  long double distance = fabsl(difference);
  return unit_test_report("a step that a double can't hold, for long double", name, distance <= 0.02L);
}

/**
 * Compare the derivatives out of the output with those out of the input, at every input.
 *
 * @return size_t
 *   The number of failures.
 */
static size_t check_outputs(void) {
  struct unit_test_tolerance tolerance = unit_test_within(1e-15);
  double from_input[2 * INPUT_COUNT];
  double from_output[2 * INPUT_COUNT];
  for (int i = 0; i < INPUT_COUNT; i++) {
    double x = (i - INPUT_LIMIT) / INPUTS_PER_UNIT;
    double sigmoid = activation_sigmoid(x);
    from_input[2 * i] = activation_sigmoid_derivative(x);
    from_output[2 * i] = activation_sigmoid_derivative_from_output(sigmoid);
    double hyperbolic_tangent = activation_tanh(x);
    from_input[2 * i + 1] = activation_tanh_derivative(x);
    from_output[2 * i + 1] = activation_tanh_derivative_from_output(hyperbolic_tangent);
  }
  return unit_test_close_array("the derivatives out of the outputs of the inputs", tolerance, from_output, from_input, 2 * INPUT_COUNT);
}

/** {@inheritdoc} */
size_t run_derivative_unit_tests(void) {
  size_t failure_count = check_known_outputs();
  failure_count += check_long_outputs();
  failure_count += check_small_step("activation_identity", activation_identityl);
  failure_count += check_small_step("activation_relu", activation_relul);
  failure_count += check_outputs();
  for (size_t i = 0; i < sizeof(derived_functions) / sizeof(derived_functions[0]); i++) {
    for (size_t j = 0; j < sizeof(slope_precisions) / sizeof(slope_precisions[0]); j++) {
      failure_count += check_slopes(&derived_functions[i], &slope_precisions[j]);
    }
    char name[NAME_SIZE];
    failure_count += check_small_step(derived_functions[i].name, derived_functions[i].valuel);
    (void)snprintf(name, sizeof(name), "the derivative of %s", derived_functions[i].name); // The names are short enough.
    failure_count += check_small_step(name, derived_functions[i].derivativel);
  }
  return failure_count;
}
