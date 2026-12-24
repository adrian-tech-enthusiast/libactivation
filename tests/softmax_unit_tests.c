#include <stdio.h>
#include <stdlib.h>
#include <test.h>
#include "../include/activation.h"
#include "unit_test_callbacks.h"
#include "softmax_unit_tests.h"

/**
 * The room for a check's name: the name of a function and the place of a value.
 */
#define NAME_SIZE 64

/**
 * The largest difference that passes: the expected values have eight digits.
 */
#define TOLERANCE 1e-6
#define TOLERANCE_F 1e-6f
#define TOLERANCE_L 1e-6L

/**
 * Unit testing for the isoftmax(x, len) function.
 *
 * @param const double *x
 *   The pointer to a vector with double values.
 * @param double *result
 *   The pointer to the vector where the output result will be stored.
 * @param double *expected
 *   The pointer to a vector with the expected double values.
 * @param int len
 *   The vector length.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_isoftmax(const double *x, double *result, double *expected, int len) {
  // A refused call writes nothing: the values in result would be the caller's.
  if (isoftmax(x, result, len) == NULL) {
    return unit_test_report("isoftmax()", 0, "a right input is refused");
  }
  int failures = 0;
  for (int i = 0; i < len; i++) {
    char name[NAME_SIZE];
    (void)snprintf(name, sizeof(name), "isoftmax(), value %d of %d", i + 1, len);  // The name always fits: two numbers of at most 11 characters.
    failures += unit_test_value(name, result[i], expected[i], TOLERANCE);
  }
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}

/**
 * Unit testing for the isoftmaxf(x, len) function.
 *
 * @param const float *x
 *   The pointer to a vector with float values.
 * @param float *result
 *   The pointer to the vector where the output result will be stored.
 * @param float *expected
 *   The pointer to a vector with the expected float values.
 * @param int len
 *   The vector length.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_isoftmaxf(const float *x, float *result, float *expected, int len) {
  // A refused call writes nothing: the values in result would be the caller's.
  if (isoftmaxf(x, result, len) == NULL) {
    return unit_test_report("isoftmaxf()", 0, "a right input is refused");
  }
  int failures = 0;
  for (int i = 0; i < len; i++) {
    char name[NAME_SIZE];
    (void)snprintf(name, sizeof(name), "isoftmaxf(), value %d of %d", i + 1, len);  // The name always fits: two numbers of at most 11 characters.
    failures += unit_test_valuef(name, result[i], expected[i], TOLERANCE_F);
  }
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}

/**
 * Unit testing for the isoftmaxl(x, len) function.
 *
 * @param const long double *x
 *   The pointer to a vector with long double values.
 * @param long double *result
 *   The pointer to the vector where the output result will be stored.
 * @param long double *expected
 *   The pointer to a vector with the expected long double values.
 * @param int len
 *   The vector length.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_isoftmaxl(const long double *x, long double *result, long double *expected, int len) {
  // A refused call writes nothing: the values in result would be the caller's.
  if (isoftmaxl(x, result, len) == NULL) {
    return unit_test_report("isoftmaxl()", 0, "a right input is refused");
  }
  int failures = 0;
  for (int i = 0; i < len; i++) {
    char name[NAME_SIZE];
    (void)snprintf(name, sizeof(name), "isoftmaxl(), value %d of %d", i + 1, len);  // The name always fits: two numbers of at most 11 characters.
    failures += unit_test_valuel(name, result[i], expected[i], TOLERANCE_L);
  }
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}

/**
 * Check one refused isoftmax call: it returns NULL and writes nothing into
 * the output vector, which must still hold its sentinel.
 *
 * @param const char *case_name
 *   The name of the refused case, for the test's output.
 * @param double *returned
 *   The pointer the refused call returned.
 * @param const double *output
 *   The pointer to the output vector.
 * @param int len
 *   The output vector length.
 * @param double sentinel
 *   The value every output element must still hold.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_isoftmax_case_refused(const char *case_name, double *returned, const double *output, int len, double sentinel) {
  int is_untouched = 1;
  for (int i = 0; i < len; i++) {
    if (output[i] != sentinel) {
      is_untouched = 0;
    }
  }
  return unit_test_report("isoftmax()", (returned == NULL && is_untouched == 1), case_name);
}

/**
 * Check one refused isoftmaxf call: it returns NULL and writes nothing into
 * the output vector, which must still hold its sentinel.
 *
 * @param const char *case_name
 *   The name of the refused case, for the test's output.
 * @param float *returned
 *   The pointer the refused call returned.
 * @param const float *output
 *   The pointer to the output vector.
 * @param int len
 *   The output vector length.
 * @param float sentinel
 *   The value every output element must still hold.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_isoftmaxf_case_refused(const char *case_name, float *returned, const float *output, int len, float sentinel) {
  int is_untouched = 1;
  for (int i = 0; i < len; i++) {
    if (output[i] != sentinel) {
      is_untouched = 0;
    }
  }
  return unit_test_report("isoftmaxf()", (returned == NULL && is_untouched == 1), case_name);
}

/**
 * Check one refused isoftmaxl call: it returns NULL and writes nothing into
 * the output vector, which must still hold its sentinel.
 *
 * @param const char *case_name
 *   The name of the refused case, for the test's output.
 * @param long double *returned
 *   The pointer the refused call returned.
 * @param const long double *output
 *   The pointer to the output vector.
 * @param int len
 *   The output vector length.
 * @param long double sentinel
 *   The value every output element must still hold.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_isoftmaxl_case_refused(const char *case_name, long double *returned, const long double *output, int len, long double sentinel) {
  int is_untouched = 1;
  for (int i = 0; i < len; i++) {
    if (output[i] != sentinel) {
      is_untouched = 0;
    }
  }
  return unit_test_report("isoftmaxl()", (returned == NULL && is_untouched == 1), case_name);
}

/**
 * Unit testing that isoftmax refuses a NULL input, a NULL output and a length
 * below 1: every refused call returns NULL and writes nothing.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_isoftmax_refusals(void) {
  // A softmax output is a probability in (0, 1), so a negative sentinel can
  // never be a valid result: it marks the output as untouched.
  const double sentinel = -1.0;
  const int len = 3;
  const double input[] = {1.0, 2.0, 3.0};
  double output[] = {sentinel, sentinel, sentinel};
  double *returned;

  // A NULL input pointer is refused.
  returned = isoftmax(NULL, output, len);
  if (unit_test_isoftmax_case_refused("NULL input pointer", returned, output, len, sentinel) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }

  // A NULL output pointer is refused.
  returned = isoftmax(input, NULL, len);
  if (unit_test_isoftmax_case_refused("NULL output pointer", returned, output, len, sentinel) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }

  // A length of 0 is refused.
  returned = isoftmax(input, output, 0);
  if (unit_test_isoftmax_case_refused("length 0", returned, output, len, sentinel) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }

  // A negative length is refused.
  returned = isoftmax(input, output, -1);
  if (unit_test_isoftmax_case_refused("length -1", returned, output, len, sentinel) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing that isoftmaxf refuses a NULL input, a NULL output and a length
 * below 1: every refused call returns NULL and writes nothing.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_isoftmaxf_refusals(void) {
  // A softmax output is a probability in (0, 1), so a negative sentinel can
  // never be a valid result: it marks the output as untouched.
  const float sentinel = -1.0f;
  const int len = 3;
  const float input[] = {1.0, 2.0, 3.0};
  float output[] = {sentinel, sentinel, sentinel};
  float *returned;

  // A NULL input pointer is refused.
  returned = isoftmaxf(NULL, output, len);
  if (unit_test_isoftmaxf_case_refused("NULL input pointer", returned, output, len, sentinel) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }

  // A NULL output pointer is refused.
  returned = isoftmaxf(input, NULL, len);
  if (unit_test_isoftmaxf_case_refused("NULL output pointer", returned, output, len, sentinel) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }

  // A length of 0 is refused.
  returned = isoftmaxf(input, output, 0);
  if (unit_test_isoftmaxf_case_refused("length 0", returned, output, len, sentinel) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }

  // A negative length is refused.
  returned = isoftmaxf(input, output, -1);
  if (unit_test_isoftmaxf_case_refused("length -1", returned, output, len, sentinel) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Unit testing that isoftmaxl refuses a NULL input, a NULL output and a length
 * below 1: every refused call returns NULL and writes nothing.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_isoftmaxl_refusals(void) {
  // A softmax output is a probability in (0, 1), so a negative sentinel can
  // never be a valid result: it marks the output as untouched.
  const long double sentinel = -1.0L;
  const int len = 3;
  const long double input[] = {1.0, 2.0, 3.0};
  long double output[] = {sentinel, sentinel, sentinel};
  long double *returned;

  // A NULL input pointer is refused.
  returned = isoftmaxl(NULL, output, len);
  if (unit_test_isoftmaxl_case_refused("NULL input pointer", returned, output, len, sentinel) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }

  // A NULL output pointer is refused.
  returned = isoftmaxl(input, NULL, len);
  if (unit_test_isoftmaxl_case_refused("NULL output pointer", returned, output, len, sentinel) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }

  // A length of 0 is refused.
  returned = isoftmaxl(input, output, 0);
  if (unit_test_isoftmaxl_case_refused("length 0", returned, output, len, sentinel) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }

  // A negative length is refused.
  returned = isoftmaxl(input, output, -1);
  if (unit_test_isoftmaxl_case_refused("length -1", returned, output, len, sentinel) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/**
 * Test the three functions with a largest value that isn't the last one.
 *
 * It is also too large for the exponential function. So a function that takes
 * another value as the maximum gives a result that isn't a number.
 *
 * @return int
 *   The constant that represent the test exit status.
 */
static int unit_test_isoftmax_maximum_in_the_middle(void) {
  const long double middle_inputl[] = {1.0L, 20000.0L, 2.0L};
  long double middle_outputl[] = {0, 0, 0};
  long double middle_expectedl[] = {0, 1, 0};
  if (unit_test_isoftmaxl(middle_inputl, middle_outputl, middle_expectedl, 3) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  const float middle_inputf[] = {1.0f, 1000.0f, 2.0f};
  float middle_outputf[] = {0, 0, 0};
  float middle_expectedf[] = {0, 1, 0};
  if (unit_test_isoftmaxf(middle_inputf, middle_outputf, middle_expectedf, 3) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  const double middle_input[] = {1.0, 1000.0, 2.0};
  double middle_output[] = {0, 0, 0};
  double middle_expected[] = {0, 1, 0};
  if (unit_test_isoftmax(middle_input, middle_output, middle_expected, 3) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}

/** {@inheritdoc} */
int run_softmax_unit_tests(void) {
  printf("Testing the Softmax functions:\n");
  printf("------------------------------\n");
  // The input vectors below are const: the functions must take them as
  // read-only, and the build fails while they do not.
  const long double inputl[] = {1.0, 2.0, 3.0, 6.0};
  long double outputl[] = {0, 0, 0, 0};
  long double expectedl[] = {0.00626879, 0.01704033, 0.04632042, 0.93037047};
  int lenl = sizeof(inputl) / sizeof(long double);
  if (unit_test_isoftmaxl(inputl, outputl, expectedl, lenl) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  const float inputf[] = {1.0, 2.0, 3.0, 6.0};
  float outputf[] = {0, 0, 0, 0};
  float expectedf[] = {0.00626879f, 0.01704033f, 0.04632042f, 0.93037047f};
  int lenf = sizeof(inputf) / sizeof(float);
  if (unit_test_isoftmaxf(inputf, outputf, expectedf, lenf) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  const double input[] = {1.0, 2.0, 3.0, 6.0};
  double output[] = {0, 0, 0, 0};
  double expected[] = {0.00626879, 0.01704033, 0.04632042, 0.93037047};
  int len = sizeof(input) / sizeof(double);
  if (unit_test_isoftmax(input, output, expected, len) == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // The largest value isn't always the last one.
  if (unit_test_isoftmax_maximum_in_the_middle() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // The refusals: a NULL input, a NULL output and a length below 1.
  if (unit_test_isoftmaxl_refusals() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_isoftmaxf_refusals() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  if (unit_test_isoftmax_refusals() == EXIT_FAILURE) {
    return EXIT_FAILURE;
  }
  // Tests Passed!.
  return EXIT_SUCCESS;
}
