#ifndef UNIT_TEST_CALLBACKS_H
#define UNIT_TEST_CALLBACKS_H

/**
 * Call a function with one double, and compare its result. The check is named after the
 * function and the input.
 *
 * @param double input
 *   The input value.
 * @param double expected_output
 *   The expected output value.
 * @param const char *callback_name
 *   The callback name.
 * @param double (*callback)(double)
 *   The pointer to the callback function.
 *
 * @return int
 *   The constant that represent the exit status.
 */
int unit_test_callback(double input, double expected_output, const char *callback_name, double (*callback)(double));

/**
 * Call a function with one float, and compare its result. The check is named after the
 * function and the input.
 *
 * @param float input
 *   The input value.
 * @param float expected_output
 *   The expected output value.
 * @param const char *callback_name
 *   The callback name.
 * @param float (*callback)(float)
 *   The pointer to the callback function.
 *
 * @return int
 *   The constant that represent the exit status.
 */
int unit_test_callbackf(float input, float expected_output, const char *callback_name, float (*callback)(float));

/**
 * Call a function with one long double, and compare its result. The check is named after the
 * function and the input.
 *
 * @param long double input
 *   The input value.
 * @param long double expected_output
 *   The expected output value.
 * @param const char *callback_name
 *   The callback name.
 * @param long double (*callback)(long double)
 *   The pointer to the callback function.
 *
 * @return int
 *   The constant that represent the exit status.
 */
int unit_test_callbackl(long double input, long double expected_output, const char *callback_name, long double (*callback)(long double));

#endif // UNIT_TEST_CALLBACKS_H
