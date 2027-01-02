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
 * @file softmax_unit_tests.c
 * @brief The tests of softmax: its results, and the calls that it refuses.
 *
 * Each call works in one small room, which holds the scores and the results. So a test
 * says what the whole room holds afterwards, and notices a value that is written where it
 * shouldn't be. The expected values were calculated with 113 bits, by libquadmath of gcc.
 */

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <test.h>
#include <test_long_double.h>
#include "../include/activation.h"
#include "../include/activation_float.h"
#include "../include/activation_long_double.h"
#include "softmax_unit_tests.h"

/**
 * The number of values in the room of a call.
 */
#define ROOM_SIZE 6

/**
 * The place of an array that is missing: the call gets NULL.
 */
#define MISSING SIZE_MAX

/**
 * What stands behind the scores before a call. No probability has this value.
 */
#define UNTOUCHED 9.0L

/**
 * The largest part of a probability that may be wrong, counted in the epsilon of
 * the precision.
 */
#define EPSILON_COUNT 8

/**
 * The room for a check's name.
 */
#define NAME_SIZE 128

/**
 * The number of scores whose exponentials a float can't add up well.
 */
#define MANY_SCORES 1000000

/**
 * The number of scores in the longer calls for double and long double.
 */
#define THOUSAND_SCORES 1000

/**
 * How many scores two arrays have that share only one value.
 */
#define FAR_COUNT 100

/**
 * A call of softmax: what the room holds, and where the arrays are in it.
 */
struct softmax_call {

  /**
   * What is special about the call.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * What the room holds before the call.
   *
   * @var long double room[ROOM_SIZE].
   */
  long double room[ROOM_SIZE];

  /**
   * Where the scores begin, or MISSING.
   *
   * @var size_t score_place.
   */
  size_t score_place;

  /**
   * Where the results begin, or MISSING.
   *
   * @var size_t output_place.
   */
  size_t output_place;

  /**
   * How many scores the function is told.
   *
   * @var size_t count.
   */
  size_t count;
};

/**
 * A call that has a result.
 */
struct softmax_result {

  /**
   * The call.
   *
   * @var struct softmax_call call.
   */
  struct softmax_call call;

  /**
   * What the room holds after the call.
   *
   * @var long double expected[ROOM_SIZE].
   */
  long double expected[ROOM_SIZE];
};

/**
 * A call that is refused.
 */
struct softmax_refusal {

  /**
   * The call.
   *
   * @var struct softmax_call call.
   */
  struct softmax_call call;

  /**
   * The answer.
   *
   * @var enum activation_status status.
   */
  enum activation_status status;
};

/**
 * Call softmax in one of the precisions.
 *
 * @param const struct softmax_call *call
 *   The call.
 * @param long double *room
 *   Receives what the room holds afterwards.
 *
 * @return enum activation_status
 *   What the function answered.
 */
typedef enum activation_status (*softmax_function)(const struct softmax_call *call, long double *room);

/**
 * A precision: its function, and how exact it is.
 */
struct softmax_precision {

  /**
   * The name of the function.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * What calls it.
   *
   * @var softmax_function run.
   */
  softmax_function run;

  /**
   * The epsilon of the precision.
   *
   * @var double epsilon.
   */
  double epsilon;

  /**
   * How many bytes a value has.
   *
   * @var size_t value_size.
   */
  size_t value_size;
};

/**
 * The calls that have a result.
 */
static const struct softmax_result softmax_results[] = {
  {{"three scores", {1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 3}, {1.0L, 2.0L, 3.0L, 0.09003057317038045799802210148449179786793L, 0.2447284710547976524729596183407627971993L, 0.6652409557748218895290182801747454049328L}},
  {{"the largest score first", {3.0L, 2.0L, 1.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 3}, {3.0L, 2.0L, 1.0L, 0.6652409557748218895290182801747454049328L, 0.2447284710547976524729596183407627971993L, 0.09003057317038045799802210148449179786793L}},
  {{"results in front of the scores", {UNTOUCHED, UNTOUCHED, UNTOUCHED, 1.0L, 2.0L, 3.0L}, 3, 0, 3}, {0.09003057317038045799802210148449179786793L, 0.2447284710547976524729596183407627971993L, 0.6652409557748218895290182801747454049328L, 1.0L, 2.0L, 3.0L}},
  {{"results in the place of the scores", {1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 0, 3}, {0.09003057317038045799802210148449179786793L, 0.2447284710547976524729596183407627971993L, 0.6652409557748218895290182801747454049328L, UNTOUCHED, UNTOUCHED, UNTOUCHED}},
  {{"the largest score in the middle", {1.0L, 20000.0L, 2.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 3}, {1.0L, 20000.0L, 2.0L, 0.0L, 1.0L, 0.0L}},
  {{"four scores", {1.0L, 2.0L, 3.0L, 6.0L, UNTOUCHED, UNTOUCHED}, 0, 0, 4}, {0.006268786887067858486573457531458841085170L, 0.01704032948159890467892576053080057059006L, 0.04632041798078524503092548400597639617814L, 0.9303704656505479918035752979317641921466L, UNTOUCHED, UNTOUCHED}},
  {{"one score", {-5.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 1}, {-5.0L, UNTOUCHED, UNTOUCHED, 1.0L, UNTOUCHED, UNTOUCHED}},
  {{"scores that are too large for the exponential", {20000.0L, 20000.5L, 20001.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 3}, {20000.0L, 20000.5L, 20001.0L, 0.1863237232258475770238007341564842334226L, 0.3071958857184983970731571445297605829106L, 0.5064803910556540259030421213137551836668L}},
  {{"scores that are too small for the exponential", {-20001.0L, -20000.5L, -20000.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 3}, {-20001.0L, -20000.5L, -20000.0L, 0.1863237232258475770238007341564842334226L, 0.3071958857184983970731571445297605829106L, 0.5064803910556540259030421213137551836668L}},
  {{"scores that are far apart", {-20000.0L, 0.0L, 20000.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 3}, {-20000.0L, 0.0L, 20000.0L, 0.0L, 0.0L, 1.0L}},
  {{"a score of -infinity", {-INFINITY, 1.0L, 2.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 3}, {-INFINITY, 1.0L, 2.0L, 0.0L, 0.2689414213699951207488407581781637256349L, 0.7310585786300048792511592418218362743651L}},
};

/**
 * The calls that are refused.
 */
static const struct softmax_refusal refused_calls[] = {
  {{"no scores", {1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, MISSING, 3, 3}, ACTIVATION_BAD_ARGUMENT},
  {{"no place for the results", {1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 3}, ACTIVATION_BAD_ARGUMENT},
  {{"a count of 0", {1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 0}, ACTIVATION_BAD_ARGUMENT},
  {{"NaN as the first score", {NAN, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 3}, ACTIVATION_NOT_FINITE},
  {{"NaN between two scores", {1.0L, NAN, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 3}, ACTIVATION_NOT_FINITE},
  {{"NaN as the last score", {1.0L, 2.0L, NAN, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 3}, ACTIVATION_NOT_FINITE},
  {{"a score of +infinity", {1.0L, INFINITY, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 3}, ACTIVATION_NOT_FINITE},
  {{"scores that are all -infinity", {-INFINITY, -INFINITY, -INFINITY, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 3}, ACTIVATION_NOT_FINITE},
  {{"NaN between two scores, and the results in their place", {1.0L, NAN, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 0, 3}, ACTIVATION_NOT_FINITE},
  {{"a score of +infinity behind the results", {UNTOUCHED, 1.0L, UNTOUCHED, INFINITY, 2.0L, UNTOUCHED}, 3, 1, 2}, ACTIVATION_NOT_FINITE},
  {{"results that begin at the second score", {1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 1, 3}, ACTIVATION_BAD_ARGUMENT},
  {{"results that begin at the last score", {1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 2, 3}, ACTIVATION_BAD_ARGUMENT},
  {{"results that end at the first score", {UNTOUCHED, UNTOUCHED, 1.0L, 2.0L, 3.0L, UNTOUCHED}, 2, 0, 3}, ACTIVATION_BAD_ARGUMENT},
  {{"results that end at the second score", {UNTOUCHED, 1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED}, 1, 0, 3}, ACTIVATION_BAD_ARGUMENT},
};

/**
 * Call activation_softmax().
 *
 * @param const struct softmax_call *call
 *   The call.
 * @param long double *room
 *   Receives what the room holds afterwards.
 *
 * @return enum activation_status
 *   What the function answered.
 */
static enum activation_status run_softmax(const struct softmax_call *call, long double *room) {
  double values[ROOM_SIZE];
  for (size_t i = 0; i < ROOM_SIZE; i++) {
    values[i] = (double)call->room[i];
  }
  const double *scores = (call->score_place == MISSING) ? NULL : &values[call->score_place];
  double *output = (call->output_place == MISSING) ? NULL : &values[call->output_place];
  enum activation_status status = activation_softmax(scores, output, call->count);
  for (size_t i = 0; i < ROOM_SIZE; i++) {
    room[i] = (long double)values[i];
  }
  return status;
}

/**
 * Call activation_softmaxf().
 *
 * @param const struct softmax_call *call
 *   The call.
 * @param long double *room
 *   Receives what the room holds afterwards.
 *
 * @return enum activation_status
 *   What the function answered.
 */
static enum activation_status run_softmaxf(const struct softmax_call *call, long double *room) {
  float values[ROOM_SIZE];
  for (size_t i = 0; i < ROOM_SIZE; i++) {
    values[i] = (float)call->room[i];
  }
  const float *scores = (call->score_place == MISSING) ? NULL : &values[call->score_place];
  float *output = (call->output_place == MISSING) ? NULL : &values[call->output_place];
  enum activation_status status = activation_softmaxf(scores, output, call->count);
  for (size_t i = 0; i < ROOM_SIZE; i++) {
    room[i] = (long double)values[i];
  }
  return status;
}

/**
 * Call activation_softmaxl().
 *
 * @param const struct softmax_call *call
 *   The call.
 * @param long double *room
 *   Receives what the room holds afterwards.
 *
 * @return enum activation_status
 *   What the function answered.
 */
static enum activation_status run_softmaxl(const struct softmax_call *call, long double *room) {
  for (size_t i = 0; i < ROOM_SIZE; i++) {
    room[i] = call->room[i];
  }
  const long double *scores = (call->score_place == MISSING) ? NULL : &room[call->score_place];
  long double *output = (call->output_place == MISSING) ? NULL : &room[call->output_place];
  enum activation_status status = activation_softmaxl(scores, output, call->count);
  return status;
}

/**
 * Tell whether a room holds what it should, but for the rounding.
 *
 * @param const long double *room
 *   The room.
 * @param const long double *expected
 *   What it should hold.
 * @param double epsilon
 *   The epsilon of the precision.
 *
 * @return bool
 *   true when it does.
 */
static bool has_values(const long double *room, const long double *expected, double epsilon) {
  size_t right_count = 0;
  for (size_t i = 0; i < ROOM_SIZE; i++) {
    long double difference = fabsl(room[i] - expected[i]);
    long double allowed = fabsl(expected[i]) * (long double)(epsilon * EPSILON_COUNT);
    bool is_same = unit_test_is_same_numberl(room[i], expected[i]);
    right_count += (is_same || difference <= allowed) ? 1 : 0;
  }
  return right_count == ROOM_SIZE;
}

/**
 * Make each call that has a result.
 *
 * @param const struct softmax_precision *precision
 *   The precision.
 *
 * @return size_t
 *   The number of failures.
 */
static size_t check_results(const struct softmax_precision *precision) {
  size_t failure_count = 0;
  for (size_t i = 0; i < sizeof(softmax_results) / sizeof(softmax_results[0]); i++) {
    const struct softmax_result *test = &softmax_results[i];
    long double room[ROOM_SIZE];
    enum activation_status status = precision->run(&test->call, room);
    bool is_right = has_values(room, test->expected, precision->epsilon);
    failure_count += unit_test_report(precision->name, test->call.name, status == ACTIVATION_OK && is_right);
  }
  return failure_count;
}

/**
 * Give what the room has to hold after a refused call. When the scores are the reason, NaN stands
 * in the place of every probability. Otherwise the room is as it was.
 *
 * @param const struct softmax_refusal *refusal
 *   The call and its answer.
 * @param long double *expected
 *   Receives the values of the room.
 */
static void expect_refusal(const struct softmax_refusal *refusal, long double *expected) {
  const struct softmax_call *call = &refusal->call;
  for (size_t i = 0; i < ROOM_SIZE; i++) {
    bool is_probability = (i >= call->output_place && i < call->output_place + call->count);
    expected[i] = (refusal->status == ACTIVATION_NOT_FINITE && is_probability) ? (long double)NAN : call->room[i];
  }
}

/**
 * Make each call that is refused, and look at the whole room afterwards.
 *
 * @param const struct softmax_precision *precision
 *   The precision.
 *
 * @return size_t
 *   The number of failures.
 */
static size_t check_refusals(const struct softmax_precision *precision) {
  size_t failure_count = 0;
  for (size_t i = 0; i < sizeof(refused_calls) / sizeof(refused_calls[0]); i++) {
    const struct softmax_refusal *refusal = &refused_calls[i];
    long double expected[ROOM_SIZE];
    expect_refusal(refusal, expected);
    long double room[ROOM_SIZE];
    enum activation_status status = precision->run(&refusal->call, room);
    bool is_right = has_values(room, expected, 0.0);
    const char *what = (refusal->status == ACTIVATION_NOT_FINITE) ? "every probability is NaN" : "nothing is written";
    char name[NAME_SIZE];
    (void)snprintf(name, sizeof(name), "%s: refused, and %s", refusal->call.name, what); // The room is enough for each name.
    failure_count += unit_test_report(precision->name, name, status == refusal->status && is_right);
  }
  return failure_count;
}

/**
 * Make calls with counts that no array can have. The last one is so large that its bytes go round
 * to a few.
 *
 * @param const struct softmax_precision *precision
 *   The precision.
 *
 * @return size_t
 *   The number of failures.
 */
static size_t check_impossible_counts(const struct softmax_precision *precision) {
  static const char *const names[] = {"a count that went below 0", "one score more than an array can have", "a count whose bytes go round to a few"};
  const size_t counts[] = {(size_t)(3 - 4), ((size_t)PTRDIFF_MAX / precision->value_size) + 1, (SIZE_MAX / precision->value_size) + 2};
  size_t failure_count = 0;
  for (size_t i = 0; i < sizeof(counts) / sizeof(counts[0]); i++) {
    const struct softmax_call call = {.name = names[i], .room = {1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, .score_place = 0, .output_place = 3, .count = counts[i]};
    long double room[ROOM_SIZE];
    enum activation_status status = precision->run(&call, room);
    bool is_untouched = has_values(room, call.room, 0.0);
    failure_count += unit_test_report(precision->name, call.name, status == ACTIVATION_BAD_ARGUMENT && is_untouched);
  }
  return failure_count;
}

/**
 * Add up the probabilities of a long vector of floats.
 *
 * @return size_t
 *   The number of failures.
 */
static size_t check_long_vector(void) {
  struct unit_test_tolerance tolerance = unit_test_within(1e-6);
  static float values[MANY_SCORES];
  for (size_t i = 0; i < MANY_SCORES; i++) {
    values[i] = (float)(i % 3) / 8.0F;
  }
  enum activation_status status = activation_softmaxf(values, values, MANY_SCORES);
  double sum = 0.0;
  for (size_t i = 0; i < MANY_SCORES; i++) {
    sum += (double)values[i];
  }
  size_t failure_count = unit_test_report("activation_softmaxf() of a million scores", "works", status == ACTIVATION_OK);
  failure_count += unit_test_close_value("the sum of a million probabilities", tolerance, sum, 1.0);
  return failure_count;
}

/**
 * Ask for the probabilities of a thousand doubles. Their scores are 0, 1/8 and 2/8 in turns, so
 * there are three probabilities.
 *
 * @return size_t
 *   The number of failures.
 */
static size_t check_thousand_scores(void) {
  struct unit_test_tolerance tolerance_1 = unit_test_within(1e-16);
  struct unit_test_tolerance tolerance_2 = unit_test_within(1e-13);
  static const double expected[] = {0.0008780256444988428685130382981548540778531, 0.0009949334008168669766489046985431737694868, 0.001127407244040149485563243074478684302576};
  static double values[THOUSAND_SCORES];
  for (size_t i = 0; i < THOUSAND_SCORES; i++) {
    values[i] = (double)(i % 3) / 8.0;
  }
  enum activation_status status = activation_softmax(values, values, THOUSAND_SCORES);
  double sum = 0.0;
  size_t right_count = 0;
  for (size_t i = 0; i < THOUSAND_SCORES; i++) {
    sum += values[i];
    right_count += unit_test_is_close(tolerance_1, values[i], expected[i % 3]) ? 1 : 0;
  }
  size_t failure_count = unit_test_report("activation_softmax() of a thousand scores", "gives each probability", status == ACTIVATION_OK && right_count == THOUSAND_SCORES);
  return failure_count + unit_test_close_value("the sum of a thousand probabilities", tolerance_2, sum, 1.0);
}

/**
 * Ask for the same probabilities of long doubles.
 *
 * @return size_t
 *   The number of failures.
 */
static size_t check_thousand_scoresl(void) {
  struct unit_test_tolerance tolerance_1 = unit_test_within(1e-16);
  struct unit_test_tolerance tolerance_2 = unit_test_within(1e-13);
  static const long double expected[] = {0.0008780256444988428685130382981548540778531L, 0.0009949334008168669766489046985431737694868L, 0.001127407244040149485563243074478684302576L};
  static long double values[THOUSAND_SCORES];
  for (size_t i = 0; i < THOUSAND_SCORES; i++) {
    values[i] = (long double)(i % 3) / 8.0L;
  }
  enum activation_status status = activation_softmaxl(values, values, THOUSAND_SCORES);
  long double sum = 0.0L;
  size_t right_count = 0;
  for (size_t i = 0; i < THOUSAND_SCORES; i++) {
    sum += values[i];
    right_count += unit_test_is_closel(tolerance_1, values[i], expected[i % 3]) ? 1 : 0;
  }
  size_t failure_count = unit_test_report("activation_softmaxl() of a thousand scores", "gives each probability", status == ACTIVATION_OK && right_count == THOUSAND_SCORES);
  return failure_count + unit_test_close_valuel("the sum of a thousand long probabilities", tolerance_2, sum, 1.0L);
}

/**
 * Ask for the probabilities of the largest long double and 0. A double has no room for that score,
 * where the two types differ.
 *
 * @return size_t
 *   The number of failures.
 */
static size_t check_largest_scorel(void) {
  const long double scores[] = {LDBL_MAX, 0.0L};
  long double probabilities[] = {UNTOUCHED, UNTOUCHED};
  enum activation_status status = activation_softmaxl(scores, probabilities, 2);
  bool is_right = unit_test_is_same_numberl(probabilities[0], 1.0L) && unit_test_is_same_numberl(probabilities[1], 0.0L);
  return unit_test_report("activation_softmaxl() of the largest long double", "gives 1 and 0", status == ACTIVATION_OK && is_right);
}

/**
 * Check that two arrays are refused when the last value of one is the first one of the other.
 *
 * @return size_t
 *   The number of failures.
 */
static size_t check_far_shift(void) {
  double values[2 * FAR_COUNT] = {0.0};
  float valuesf[2 * FAR_COUNT] = {0.0F};
  long double valuesl[2 * FAR_COUNT] = {0.0L};
  size_t last = FAR_COUNT - 1;
  bool is_refused = activation_softmax(values, &values[last], FAR_COUNT) == ACTIVATION_BAD_ARGUMENT && activation_softmax(&values[last], values, FAR_COUNT) == ACTIVATION_BAD_ARGUMENT;
  bool is_refusedf = activation_softmaxf(valuesf, &valuesf[last], FAR_COUNT) == ACTIVATION_BAD_ARGUMENT && activation_softmaxf(&valuesf[last], valuesf, FAR_COUNT) == ACTIVATION_BAD_ARGUMENT;
  bool is_refusedl = activation_softmaxl(valuesl, &valuesl[last], FAR_COUNT) == ACTIVATION_BAD_ARGUMENT && activation_softmaxl(&valuesl[last], valuesl, FAR_COUNT) == ACTIVATION_BAD_ARGUMENT;
  size_t failure_count = unit_test_report("activation_softmax()", "refuses 100 scores that share one value with the results", is_refused);
  failure_count += unit_test_report("activation_softmaxf()", "refuses 100 scores that share one value with the results", is_refusedf);
  return failure_count + unit_test_report("activation_softmaxl()", "refuses 100 scores that share one value with the results", is_refusedl);
}

/** {@inheritdoc} */
size_t run_softmax_unit_tests(void) {
  double long_epsilon = unit_test_long_double_epsilon();
  const struct softmax_precision precisions[] = {
    {"activation_softmax()", run_softmax, DBL_EPSILON, sizeof(double)},
    {"activation_softmaxf()", run_softmaxf, (double)FLT_EPSILON, sizeof(float)},
    {"activation_softmaxl()", run_softmaxl, long_epsilon, sizeof(long double)},
  };
  size_t failure_count = check_long_vector();
  failure_count += check_thousand_scores();
  failure_count += check_thousand_scoresl();
  failure_count += check_largest_scorel();
  failure_count += check_far_shift();
  for (size_t i = 0; i < sizeof(precisions) / sizeof(precisions[0]); i++) {
    failure_count += check_results(&precisions[i]);
    failure_count += check_refusals(&precisions[i]);
    failure_count += check_impossible_counts(&precisions[i]);
  }
  return failure_count;
}
