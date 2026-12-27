/**
 * @file shared_function_unit_tests.c
 * @brief The tests of the functions that softmax and GELU share with other libraries.
 *
 * Each result here is exact, so it has to be the same in the three precisions.
 */

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <test.h>
#include "../include/activation.h"
#include "shared_function_unit_tests.h"

/**
 * The room for the name of a check.
 */
#define NAME_SIZE 100

/**
 * The most values that a case has.
 */
#define MOST_VALUES 4

/**
 * The number of values in the room in which two arrays stand.
 */
#define ROOM_SIZE 9

/**
 * A number, a weight, and what activation_weigh() has to give.
 */
struct weight_case {

  /**
   * The number.
   *
   * @var long double x.
   */
  long double x;

  /**
   * The weight.
   *
   * @var long double factor.
   */
  long double factor;

  /**
   * The product.
   *
   * @var long double expected.
   */
  long double expected;
};

/**
 * The weights. The usual product is NaN in the first three.
 */
static const struct weight_case weight_cases[] = {
  {INFINITY, 0.0L, 0.0L},
  {-INFINITY, 0.0L, 0.0L},
  {NAN, 0.0L, 0.0L},
  {3.0L, 0.0L, 0.0L},
  {3.0L, 0.25L, 0.75L},
  {-3.0L, 0.25L, -0.75L},
  {3.0L, -0.5L, -1.5L},
  {INFINITY, 0.25L, INFINITY},
  {-INFINITY, 0.25L, -INFINITY},
  {NAN, 0.25L, NAN},
  {3.0L, NAN, NAN},
  {0.0L, INFINITY, NAN},
};

/**
 * Multiply each number by its weight.
 *
 * @return int
 *   The number of failures.
 */
static int check_weights(void) {
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(weight_cases) / sizeof(weight_cases[0]); i++) {
    const struct weight_case *test = &weight_cases[i];
    double product = activation_weigh((double)test->x, (double)test->factor);
    float productf = activation_weighf((float)test->x, (float)test->factor);
    long double productl = activation_weighl(test->x, test->factor);
    char name[NAME_SIZE];
    (void)snprintf(name, sizeof(name), "activation_weigh() of %Lg and %Lg", test->x, test->factor);  // The room is enough for each case.
    failure_count += unit_test_value(name, product, (double)test->expected, 0.0);
    (void)snprintf(name, sizeof(name), "activation_weighf() of %Lg and %Lg", test->x, test->factor);  // The same.
    failure_count += unit_test_valuef(name, productf, (float)test->expected, 0.0f);
    (void)snprintf(name, sizeof(name), "activation_weighl() of %Lg and %Lg", test->x, test->factor);  // The same.
    failure_count += unit_test_valuel(name, productl, test->expected, 0.0L);
  }
  return failure_count;
}

/**
 * Some values, and the largest one.
 */
struct largest_case {

  /**
   * What is special about them.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The values.
   *
   * @var long double values[MOST_VALUES].
   */
  long double values[MOST_VALUES];

  /**
   * How many there are.
   *
   * @var int count.
   */
  int count;

  /**
   * The largest one, or NaN.
   *
   * @var long double expected.
   */
  long double expected;
};

/**
 * The values. What stands behind the last one is larger, so reading too far shows.
 */
static const struct largest_case largest_cases[] = {
  {"the largest first", {3.0L, 1.0L, 2.0L, 9.0L}, 3, 3.0L},
  {"the largest in the middle", {1.0L, 3.0L, 2.0L, 9.0L}, 3, 3.0L},
  {"the largest last", {1.0L, 2.0L, 3.0L, 9.0L}, 3, 3.0L},
  {"numbers below 0", {-3.0L, -1.0L, -2.0L, 9.0L}, 3, -1.0L},
  {"one value", {-5.0L, 9.0L, 9.0L, 9.0L}, 1, -5.0L},
  {"NaN first", {NAN, 1.0L, 2.0L, 9.0L}, 3, NAN},
  {"NaN in the middle", {1.0L, NAN, 2.0L, 9.0L}, 3, NAN},
  {"NaN last", {1.0L, 2.0L, NAN, 9.0L}, 3, NAN},
  {"NaN behind +infinity", {INFINITY, NAN, 2.0L, 9.0L}, 3, NAN},
  {"+infinity", {1.0L, INFINITY, 2.0L, 9.0L}, 3, INFINITY},
  {"-infinity beside a number", {-INFINITY, -7.0L, -INFINITY, 9.0L}, 3, -7.0L},
  {"nothing but -infinity", {-INFINITY, -INFINITY, -INFINITY, 9.0L}, 3, -INFINITY},
};

/**
 * Look for the largest value of each case.
 *
 * @return int
 *   The number of failures.
 */
static int check_largest_scores(void) {
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(largest_cases) / sizeof(largest_cases[0]); i++) {
    const struct largest_case *test = &largest_cases[i];
    double values[MOST_VALUES];
    float valuesf[MOST_VALUES];
    for (int k = 0; k < MOST_VALUES; k++) {
      values[k] = (double)test->values[k];
      valuesf[k] = (float)test->values[k];
    }
    double largest = activation_largest_score(values, test->count);
    float largestf = activation_largest_scoref(valuesf, test->count);
    long double largestl = activation_largest_scorel(test->values, test->count);
    char name[NAME_SIZE];
    (void)snprintf(name, sizeof(name), "activation_largest_score(), %s", test->name);  // The room is enough for each case.
    failure_count += unit_test_value(name, largest, (double)test->expected, 0.0);
    (void)snprintf(name, sizeof(name), "activation_largest_scoref(), %s", test->name);  // The same.
    failure_count += unit_test_valuef(name, largestf, (float)test->expected, 0.0f);
    (void)snprintf(name, sizeof(name), "activation_largest_scorel(), %s", test->name);  // The same.
    failure_count += unit_test_valuel(name, largestl, test->expected, 0.0L);
  }
  return failure_count;
}

/**
 * Two arrays in one room.
 */
struct shift_case {

  /**
   * How they stand.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * Where the input begins.
   *
   * @var int input_place.
   */
  int input_place;

  /**
   * Where the output begins.
   *
   * @var int output_place.
   */
  int output_place;

  /**
   * The length of each.
   *
   * @var int len.
   */
  int len;

  /**
   * 1 when one begins inside the other, but not at the same place; otherwise 0.
   *
   * @var int expected.
   */
  int expected;
};

/**
 * The arrays.
 */
static const struct shift_case shift_cases[] = {
  {"one array in the place of both", 3, 3, 3, 0},
  {"the output at the second value of the input", 3, 4, 3, 1},
  {"the output at the last value of the input", 3, 5, 3, 1},
  {"the output right behind the input", 3, 6, 3, 0},
  {"the input at the second value of the output", 4, 3, 3, 1},
  {"the input at the last value of the output", 5, 3, 3, 1},
  {"the input right behind the output", 6, 3, 3, 0},
  {"two values that stand side by side", 3, 4, 1, 0},
  {"a length of 0", 3, 4, 0, 0},
};

/**
 * Ask about each pair of arrays.
 *
 * @return int
 *   The number of failures.
 */
static int check_shifted_arrays(void) {
  static const double room[ROOM_SIZE];
  static const float roomf[ROOM_SIZE];
  static const long double rooml[ROOM_SIZE];
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(shift_cases) / sizeof(shift_cases[0]); i++) {
    const struct shift_case *test = &shift_cases[i];
    int answer = activation_arrays_are_shifted(&room[test->input_place], &room[test->output_place], test->len);
    int answerf = activation_arrays_are_shiftedf(&roomf[test->input_place], &roomf[test->output_place], test->len);
    int answerl = activation_arrays_are_shiftedl(&rooml[test->input_place], &rooml[test->output_place], test->len);
    failure_count += unit_test_report("activation_arrays_are_shifted()", answer == test->expected, test->name);
    failure_count += unit_test_report("activation_arrays_are_shiftedf()", answerf == test->expected, test->name);
    failure_count += unit_test_report("activation_arrays_are_shiftedl()", answerl == test->expected, test->name);
  }
  return failure_count;
}

/** {@inheritdoc} */
int run_shared_function_unit_tests(void) {
  int failure_count = check_weights();
  failure_count += check_largest_scores();
  failure_count += check_shifted_arrays();
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
