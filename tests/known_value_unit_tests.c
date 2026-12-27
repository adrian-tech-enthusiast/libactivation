/**
 * @file known_value_unit_tests.c
 * @brief The tests of the functions that take one number.
 *
 * The expected values were calculated from the definitions in the header with 1,300 digits. They
 * have 40, which is more than any long double keeps.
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

  /**
   * The largest error that passes, as a part of the result, counted in the epsilon of
   * the precision. With 0, the result has to be exactly this one.
   *
   * @var int epsilon_count.
   */
  int epsilon_count;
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
};

/**
 * Values of the sigmoid.
 */
static const struct known_value sigmoid_values[] = {
  {0.0L, 0.5L, 0},
  {1.0L, 0.7310585786300048792511592418218362743651L, 8},
  {-1.0L, 0.2689414213699951207488407581781637256349L, 8},
  {10.0L, 0.9999546021312975656054952237672365105449L, 8},
  {-10.0L, 4.539786870243439450477623276348945509369e-05L, 8},
  {-80.0L, 1.804851387845415172312128357350027388596e-35L, 8},
  {-88.0L, 6.054601895401185884531860533810599287732e-39L, 8},
  {-709.0L, 1.216780750623423065516434670348719978488e-308L, 8},
  {400.0L, 1.0L, 0},
  {INFINITY, 1.0L, 0},
  {-INFINITY, 0.0L, 0},
  {NAN, NAN, 0},
};

/**
 * Values of the derivative of the sigmoid: the same on both sides of 0. At 17 and at 40,
 * sigmoid(x) is 1 for a float and for a double, so sigmoid(x) * (1 - sigmoid(x)) would be 0.
 */
static const struct known_value sigmoid_derivative_values[] = {
  {0.0L, 0.25L, 0},
  {1.0L, 0.1966119332414818525374247335859090256223L, 8},
  {-1.0L, 0.1966119332414818525374247335859090256223L, 8},
  {2.0L, 0.1049935854035065173486241847604253612293L, 8},
  {-2.0L, 0.1049935854035065173486241847604253612293L, 8},
  {10.0L, 4.539580773595167103244204317133709514410e-05L, 8},
  {17.0L, 4.139937376003501637669746319739749698298e-08L, 8},
  {30.0L, 9.357622968838423302763293165131387718083e-14L, 8},
  {-30.0L, 9.357622968838423302763293165131387718083e-14L, 8},
  {40.0L, 4.248354255291588959232207025950354801666e-18L, 8},
  {80.0L, 1.804851387845415172312128357350027356021e-35L, 8},
  {INFINITY, 0.0L, 0},
  {-INFINITY, 0.0L, 0},
  {NAN, NAN, 0},
};

/**
 * Values of tanh. Near 0 it is nearly x.
 */
static const struct known_value tanh_values[] = {
  {0.0L, 0.0L, 0},
  {0x1p-30L, 9.313225746154785153557354776845613038462e-10L, 8},
  {-0x1p-30L, -9.313225746154785153557354776845613038462e-10L, 8},
  {0x1p-10L, 0.0009765621895592602185840752701467717628470L, 8},
  {0.25L, 0.2449186624037091292778011314910169575066L, 8},
  {-0.25L, -0.2449186624037091292778011314910169575066L, 8},
  {1.0L, 0.7615941559557648881194582826047935904128L, 8},
  {-1.0L, -0.7615941559557648881194582826047935904128L, 8},
  {5.0L, 0.9999092042625951312109904475344730210898L, 8},
  {-5.0L, -0.9999092042625951312109904475344730210898L, 8},
  {20.0L, 0.9999999999999999915032914894168220454386L, 8},
  {-20.0L, -0.9999999999999999915032914894168220454386L, 8},
  {400.0L, 1.0L, 0},
  {-400.0L, -1.0L, 0},
  {7000.0L, 1.0L, 0},
  {-7000.0L, -1.0L, 0},
  {INFINITY, 1.0L, 0},
  {-INFINITY, -1.0L, 0},
  {NAN, NAN, 0},
};

/**
 * Values of the derivative of tanh: the same on both sides of 0. At 20, tanh(x) is 1 for a
 * float and for a double, so 1 - tanh(x)^2 would be 0.
 */
static const struct known_value tanh_derivative_values[] = {
  {0.0L, 1.0L, 0},
  {1.0L, 0.4199743416140260693944967390417014449172L, 8},
  {-1.0L, 0.4199743416140260693944967390417014449172L, 8},
  {2.0L, 0.07065082485316446568624765586105479231213L, 8},
  {-2.0L, 0.07065082485316446568624765586105479231213L, 8},
  {5.0L, 0.0001815832309438066841297681726853483805764L, 8},
  {-5.0L, 0.0001815832309438066841297681726853483805764L, 8},
  {8.0L, 4.501405975637291672681217254306433509414e-07L, 8},
  {16.0L, 5.065666219637541984377117773795111661173e-14L, 8},
  {-16.0L, 5.065666219637541984377117773795111661173e-14L, 8},
  {20.0L, 1.699341702116635583692882810380141920667e-17L, 8},
  {300.0L, 1.060158621201724326535471778907833080612e-260L, 8},
  {7000.0L, 0.0L, 0},
  {INFINITY, 0.0L, 0},
  {-INFINITY, 0.0L, 0},
  {NAN, NAN, 0},
};

/**
 * Values of ReLU.
 */
static const struct known_value relu_values[] = {
  {0.0L, 0.0L, 0},
  {2.5L, 2.5L, 0},
  {-2.5L, 0.0L, 0},
  {1000.0L, 1000.0L, 0},
  {-1000.0L, 0.0L, 0},
  {0x1p-100L, 0x1p-100L, 0},
  {-0x1p-100L, 0.0L, 0},
  {INFINITY, INFINITY, 0},
  {-INFINITY, 0.0L, 0},
  {NAN, NAN, 0},
};

/**
 * Values of the identity.
 */
static const struct known_value identity_values[] = {
  {0.0L, 0.0L, 0},
  {2.5L, 2.5L, 0},
  {-2.5L, -2.5L, 0},
  {1000.0L, 1000.0L, 0},
  {-1000.0L, -1000.0L, 0},
  {0x1p-100L, 0x1p-100L, 0},
  {-0x1p-100L, -0x1p-100L, 0},
  {INFINITY, INFINITY, 0},
  {-INFINITY, -INFINITY, 0},
  {NAN, NAN, 0},
};

/**
 * Values of GELU. At x = -10 it is so small that 1 + erf() would give 0.
 *
 * Far below 0, x / sqrt(2) is all that costs digits: its error is at most one epsilon, and
 * erfc() makes x * x times as much of it. So this many epsilons pass there. Below about -13
 * for a float and -37 for a double, the result is too small to keep its digits.
 */
static const struct known_value gelu_values[] = {
  {0.0L, 0.0L, 0},
  {1.0L, 0.8413447460685429485852325456320379224779L, 8},
  {-1.0L, -0.1586552539314570514147674543679620775221L, 8},
  {2.0L, 1.954499736103641585599434725666933125056L, 8},
  {-2.0L, -0.04550026389635841440056527433306687494355L, 8},
  {-5.0L, -1.433257859395969558368761664373226769272e-06L, 25},
  {-10.0L, -7.619853024160526065973343251599308363504e-23L, 100},
  {-13.0L, -7.952313719414843586957772704307292488647e-38L, 169},
  {-37.0L, -2.118461352334093424392781242861084612880e-298L, 1369},
  {400.0L, 400.0L, 0},
  {-400.0L, 0.0L, 0},
  {INFINITY, INFINITY, 0},
  {-INFINITY, 0.0L, 0},
  {NAN, NAN, 0},
};

/**
 * Values of the derivative of GELU.
 */
static const struct known_value gelu_derivative_values[] = {
  {0.0L, 0.5L, 0},
  {1.0L, 1.083315470587686298383062738567598577307L, 8},
  {-1.0L, -0.08331547058768629838306273856759857730658L, 8},
  {2.0L, 1.085231801078196896700845763654893726008L, 8},
  {-2.0L, -0.08523180107819689670084576365489372600785L, 8},
  {-5.0L, -7.146946001792294627867445835157415481243e-06L, 8},
  {-10.0L, -7.618400096464814085679300147525884151724e-22L, 8},
  {-13.0L, -1.033730444011335615024140795445304050700e-36L, 8},
  {-37.0L, -7.838298669418516242529885072748364479338e-297L, 8},
  {400.0L, 1.0L, 0},
  {-400.0L, 0.0L, 0},
  {INFINITY, 1.0L, 0},
  {-INFINITY, 0.0L, 0},
  {NAN, NAN, 0},
};

/**
 * Every function.
 */
static const struct known_function known_functions[] = {
  {"activation_sigmoid", activation_sigmoid, activation_sigmoidf, activation_sigmoidl, sigmoid_values, sizeof(sigmoid_values) / sizeof(sigmoid_values[0])},
  {"activation_sigmoid_derivative", activation_sigmoid_derivative, activation_sigmoid_derivativef, activation_sigmoid_derivativel, sigmoid_derivative_values, sizeof(sigmoid_derivative_values) / sizeof(sigmoid_derivative_values[0])},
  {"activation_tanh", activation_tanh, activation_tanhf, activation_tanhl, tanh_values, sizeof(tanh_values) / sizeof(tanh_values[0])},
  {"activation_tanh_derivative", activation_tanh_derivative, activation_tanh_derivativef, activation_tanh_derivativel, tanh_derivative_values, sizeof(tanh_derivative_values) / sizeof(tanh_derivative_values[0])},
  {"activation_relu", activation_relu, activation_reluf, activation_relul, relu_values, sizeof(relu_values) / sizeof(relu_values[0])},
  {"activation_identity", activation_identity, activation_identityf, activation_identityl, identity_values, sizeof(identity_values) / sizeof(identity_values[0])},
  {"activation_gelu", activation_gelu, activation_geluf, activation_gelul, gelu_values, sizeof(gelu_values) / sizeof(gelu_values[0])},
  {"activation_gelu_derivative", activation_gelu_derivative, activation_gelu_derivativef, activation_gelu_derivativel, gelu_derivative_values, sizeof(gelu_derivative_values) / sizeof(gelu_derivative_values[0])},
};

/**
 * Give the largest difference that passes: a part of the expected value, however
 * small that is.
 *
 * @param const struct known_value *known
 *   The input and the result.
 * @param double epsilon
 *   The epsilon of the precision.
 *
 * @return long double
 *   The difference.
 */
static long double allowed_difference(const struct known_value *known, double epsilon) {
  // For an infinity and for NaN, the product below would be NaN.
  if (known->epsilon_count == 0) {
    return 0.0L;
  }
  double part = epsilon * known->epsilon_count;
  return fabsl(known->expected) * (long double)part;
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
  long double double_difference = allowed_difference(known, DBL_EPSILON);
  long double float_difference = allowed_difference(known, (double)FLT_EPSILON);
  double long_epsilon = long_double_epsilon();
  long double long_double_difference = allowed_difference(known, long_epsilon);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s(%Lg) for a double", function->name, known->x);  // The room is enough for each name.
  int failure_count = unit_test_value(name, double_result, (double)known->expected, (double)double_difference);
  (void)snprintf(name, sizeof(name), "%s(%Lg) for a float", function->name, known->x);  // The same.
  failure_count += unit_test_valuef(name, float_result, (float)known->expected, (float)float_difference);
  (void)snprintf(name, sizeof(name), "%s(%Lg) for a long double", function->name, known->x);  // The same.
  failure_count += unit_test_valuel(name, long_double_result, known->expected, long_double_difference);
  return failure_count;
}

/**
 * The last whole numbers for which the sigmoid of a long double is neither 0 nor 1.
 */
struct sigmoid_ends {

  /**
   * How many bits a long double has.
   *
   * @var int bit_count.
   */
  int bit_count;

  /**
   * The last input whose result is below 1.
   *
   * @var int last_below_one.
   */
  int last_below_one;

  /**
   * The last input whose result is above 0.
   *
   * @var int last_above_zero.
   */
  int last_above_zero;
};

/**
 * These inputs for each long double that is known: one that keeps no more than a double, as
 * under Valgrind, the one of x86, and the one with 113 bits.
 */
static const struct sigmoid_ends known_ends[] = {
  {53, 36, -709},
  {64, 44, -11356},
  {113, 78, -11356},
};

/**
 * Find these inputs for the long double of this machine.
 *
 * @return const struct sigmoid_ends*
 *   The inputs; NULL for a long double that isn't known.
 */
static const struct sigmoid_ends *find_sigmoid_ends(void) {
  double epsilon = long_double_epsilon();
  int bit_count = (epsilon == DBL_EPSILON) ? DBL_MANT_DIG : LDBL_MANT_DIG;
  for (size_t i = 0; i < sizeof(known_ends) / sizeof(known_ends[0]); i++) {
    if (known_ends[i].bit_count == bit_count) {
      return &known_ends[i];
    }
  }
  return NULL;
}

/**
 * Check where the sigmoid of a double is rounded to exactly 1, and where to 0. The known
 * values can't show it: there, a small error passes.
 *
 * @return int
 *   The number of failures.
 */
static int check_sigmoid_ends(void) {
  double below_one = activation_sigmoid(36.0);
  double one = activation_sigmoid(37.0);
  double above_zero = activation_sigmoid(-709.0);
  double zero = activation_sigmoid(-710.0);
  int failure_count = unit_test_report("activation_sigmoid()", below_one < 1 && one == 1, "is below 1 for 36, and 1 for 37");
  return failure_count + unit_test_report("activation_sigmoid()", above_zero > 0 && zero == 0, "is above 0 for -709, and 0 for -710");
}

/**
 * Check the same for a float.
 *
 * @return int
 *   The number of failures.
 */
static int check_sigmoidf_ends(void) {
  float below_one = activation_sigmoidf(16.0f);
  float one = activation_sigmoidf(17.0f);
  float above_zero = activation_sigmoidf(-88.0f);
  float zero = activation_sigmoidf(-89.0f);
  int failure_count = unit_test_report("activation_sigmoidf()", below_one < 1 && one == 1, "is below 1 for 16, and 1 for 17");
  return failure_count + unit_test_report("activation_sigmoidf()", above_zero > 0 && zero == 0, "is above 0 for -88, and 0 for -89");
}

/**
 * Check the same for a long double.
 *
 * @return int
 *   The number of failures.
 */
static int check_sigmoidl_ends(void) {
  const struct sigmoid_ends *ends = find_sigmoid_ends();
  if (ends == NULL) {
    return unit_test_report("activation_sigmoidl()", 0, "has a long double whose bits this test knows");
  }
  long double below_one = activation_sigmoidl(ends->last_below_one);
  long double one = activation_sigmoidl(ends->last_below_one + 1);
  long double above_zero = activation_sigmoidl(ends->last_above_zero);
  long double zero = activation_sigmoidl(ends->last_above_zero - 1);
  char what[NAME_SIZE];
  (void)snprintf(what, sizeof(what), "is below 1 for %d, and 1 for the next number", ends->last_below_one);  // The room is enough for each number.
  int failure_count = unit_test_report("activation_sigmoidl()", below_one < 1 && one == 1, what);
  (void)snprintf(what, sizeof(what), "is above 0 for %d, and 0 for the number before", ends->last_above_zero);  // The same.
  return failure_count + unit_test_report("activation_sigmoidl()", above_zero > 0 && zero == 0, what);
}

/**
 * Check the sign of GELU far below 0: unit_test_value() takes 0 and -0 for the same number.
 *
 * @return int
 *   The number of failures.
 */
static int check_gelu_zero(void) {
  double value = activation_gelu(-400.0);
  float valuef = activation_geluf(-400.0f);
  long double valuel = activation_gelul(-400.0L);
  int has_sign = signbit(value) || signbit(valuef) || signbit(valuel);
  return unit_test_report("activation_gelu(), activation_geluf() and activation_gelul()", has_sign == 0, "give 0 far below 0, and not -0");
}

/**
 * Check that tanh keeps the sign of a zero.
 *
 * @return int
 *   The number of failures.
 */
static int check_tanh_zero(void) {
  double value = activation_tanh(-0.0);
  float valuef = activation_tanhf(-0.0f);
  long double valuel = activation_tanhl(-0.0L);
  int has_sign = signbit(value) && signbit(valuef) && signbit(valuel);
  return unit_test_report("activation_tanh(), activation_tanhf() and activation_tanhl()", has_sign == 1, "give -0 for -0");
}

/** {@inheritdoc} */
int run_known_value_unit_tests(void) {
  int failure_count = check_sigmoid_ends();
  failure_count += check_sigmoidf_ends();
  failure_count += check_sigmoidl_ends();
  failure_count += check_gelu_zero();
  failure_count += check_tanh_zero();
  for (size_t i = 0; i < sizeof(known_functions) / sizeof(known_functions[0]); i++) {
    for (size_t j = 0; j < known_functions[i].value_count; j++) {
      failure_count += check_known_value(&known_functions[i], &known_functions[i].values[j]);
    }
  }
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
