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
#include <stdio.h>
#include <stdlib.h>
#include <test.h>
#include "../include/activation.h"
#include "softmax_unit_tests.h"
#include "test_precision.h"

/**
 * The number of values in the room of a call.
 */
#define ROOM_SIZE 6

/**
 * The place of an array that is missing: the call gets NULL.
 */
#define MISSING (-1)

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
   * @var int score_place.
   */
  int score_place;

  /**
   * Where the results begin, or MISSING.
   *
   * @var int output_place.
   */
  int output_place;

  /**
   * The length that the function is told.
   *
   * @var int len.
   */
  int len;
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
 * Call softmax in one of the precisions.
 *
 * @param const struct softmax_call *call
 *   The call.
 * @param long double *room
 *   Receives what the room holds afterwards.
 *
 * @return int
 *   0 when the function gave its output back, 1 when it gave NULL.
 */
typedef int (*softmax_function)(const struct softmax_call *call, long double *room);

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
static const struct softmax_call refused_calls[] = {
  {"no scores", {1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, MISSING, 3, 3},
  {"no place for the results", {1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, MISSING, 3},
  {"a length of 0", {1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 0},
  {"a length of -1", {1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, -1},
  {"NaN as the first score", {NAN, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 3},
  {"NaN between two scores", {1.0L, NAN, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 3},
  {"NaN as the last score", {1.0L, 2.0L, NAN, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 3},
  {"a score of +infinity", {1.0L, INFINITY, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 3},
  {"scores that are all -infinity", {-INFINITY, -INFINITY, -INFINITY, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 3, 3},
  {"results that begin at the second score", {1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 1, 3},
  {"results that begin at the last score", {1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED, UNTOUCHED}, 0, 2, 3},
  {"results that end at the first score", {UNTOUCHED, UNTOUCHED, 1.0L, 2.0L, 3.0L, UNTOUCHED}, 2, 0, 3},
  {"results that end at the second score", {UNTOUCHED, 1.0L, 2.0L, 3.0L, UNTOUCHED, UNTOUCHED}, 1, 0, 3},
};

/**
 * Call activation_softmax().
 *
 * @param const struct softmax_call *call
 *   The call.
 * @param long double *room
 *   Receives what the room holds afterwards.
 *
 * @return int
 *   0 when the function gave its output back, 1 when it gave NULL.
 */
static int run_softmax(const struct softmax_call *call, long double *room) {
  double values[ROOM_SIZE];
  for (int i = 0; i < ROOM_SIZE; i++) {
    values[i] = (double)call->room[i];
  }
  const double *scores = (call->score_place == MISSING) ? NULL : &values[call->score_place];
  double *output = (call->output_place == MISSING) ? NULL : &values[call->output_place];
  const double *result = activation_softmax(scores, output, call->len);
  for (int i = 0; i < ROOM_SIZE; i++) {
    room[i] = (long double)values[i];
  }
  return result == NULL || result != output;
}

/**
 * Call activation_softmaxf().
 *
 * @param const struct softmax_call *call
 *   The call.
 * @param long double *room
 *   Receives what the room holds afterwards.
 *
 * @return int
 *   0 when the function gave its output back, 1 when it gave NULL.
 */
static int run_softmaxf(const struct softmax_call *call, long double *room) {
  float values[ROOM_SIZE];
  for (int i = 0; i < ROOM_SIZE; i++) {
    values[i] = (float)call->room[i];
  }
  const float *scores = (call->score_place == MISSING) ? NULL : &values[call->score_place];
  float *output = (call->output_place == MISSING) ? NULL : &values[call->output_place];
  const float *result = activation_softmaxf(scores, output, call->len);
  for (int i = 0; i < ROOM_SIZE; i++) {
    room[i] = (long double)values[i];
  }
  return result == NULL || result != output;
}

/**
 * Call activation_softmaxl().
 *
 * @param const struct softmax_call *call
 *   The call.
 * @param long double *room
 *   Receives what the room holds afterwards.
 *
 * @return int
 *   0 when the function gave its output back, 1 when it gave NULL.
 */
static int run_softmaxl(const struct softmax_call *call, long double *room) {
  for (int i = 0; i < ROOM_SIZE; i++) {
    room[i] = call->room[i];
  }
  const long double *scores = (call->score_place == MISSING) ? NULL : &room[call->score_place];
  long double *output = (call->output_place == MISSING) ? NULL : &room[call->output_place];
  const long double *result = activation_softmaxl(scores, output, call->len);
  return result == NULL || result != output;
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
 * @return int
 *   1 when it does, otherwise 0.
 */
static int has_values(const long double *room, const long double *expected, double epsilon) {
  int right_count = 0;
  for (int i = 0; i < ROOM_SIZE; i++) {
    long double difference = fabsl(room[i] - expected[i]);
    long double allowed = fabsl(expected[i]) * (long double)(epsilon * EPSILON_COUNT);
    int is_same = unit_test_is_same_numberl(room[i], expected[i]);
    right_count += is_same || difference <= allowed;
  }
  return right_count == ROOM_SIZE;
}

/**
 * Make each call that has a result.
 *
 * @param const struct softmax_precision *precision
 *   The precision.
 *
 * @return int
 *   The number of failures.
 */
static int check_results(const struct softmax_precision *precision) {
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(softmax_results) / sizeof(softmax_results[0]); i++) {
    const struct softmax_result *test = &softmax_results[i];
    long double room[ROOM_SIZE];
    int is_refused = precision->run(&test->call, room);
    int is_right = has_values(room, test->expected, precision->epsilon);
    failure_count += unit_test_report(precision->name, is_refused == 0 && is_right != 0, test->call.name);
  }
  return failure_count;
}

/**
 * Make each call that is refused: the room holds the same as before.
 *
 * @param const struct softmax_precision *precision
 *   The precision.
 *
 * @return int
 *   The number of failures.
 */
static int check_refusals(const struct softmax_precision *precision) {
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(refused_calls) / sizeof(refused_calls[0]); i++) {
    const struct softmax_call *call = &refused_calls[i];
    long double room[ROOM_SIZE];
    int is_refused = precision->run(call, room);
    int is_unchanged = has_values(room, call->room, 0.0);
    char name[NAME_SIZE];
    (void)snprintf(name, sizeof(name), "%s: refused, and nothing is written", call->name);  // The room is enough for each name.
    failure_count += unit_test_report(precision->name, is_refused != 0 && is_unchanged != 0, name);
  }
  return failure_count;
}

/**
 * Add up the probabilities of a long vector of floats.
 *
 * @return int
 *   The number of failures.
 */
static int check_long_vector(void) {
  static float values[MANY_SCORES];
  for (int i = 0; i < MANY_SCORES; i++) {
    values[i] = (float)(i % 3) / 8.0f;
  }
  const float *result = activation_softmaxf(values, values, MANY_SCORES);
  double sum = 0.0;
  for (int i = 0; i < MANY_SCORES; i++) {
    sum += (double)values[i];
  }
  int failure_count = unit_test_report("activation_softmaxf() of a million scores", result == values, "gives its output back");
  failure_count += unit_test_value("the sum of a million probabilities", sum, 1.0, 1e-6);
  return failure_count;
}

/** {@inheritdoc} */
int run_softmax_unit_tests(void) {
  double long_epsilon = long_double_epsilon();
  const struct softmax_precision precisions[] = {
    {"activation_softmax()", run_softmax, DBL_EPSILON},
    {"activation_softmaxf()", run_softmaxf, (double)FLT_EPSILON},
    {"activation_softmaxl()", run_softmaxl, long_epsilon},
  };
  int failure_count = check_long_vector();
  for (size_t i = 0; i < sizeof(precisions) / sizeof(precisions[0]); i++) {
    failure_count += check_results(&precisions[i]);
    failure_count += check_refusals(&precisions[i]);
  }
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
