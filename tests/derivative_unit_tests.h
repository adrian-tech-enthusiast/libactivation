/**
 * @file derivative_unit_tests.h
 * @brief The tests that compare each derivative with the slope of its function.
 */

#ifndef DERIVATIVE_UNIT_TESTS_H
#define DERIVATIVE_UNIT_TESTS_H

/**
 * Compare the derivatives of the sigmoid, tanh and GELU with the slopes of the three functions,
 * in the three precisions.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed, otherwise EXIT_FAILURE.
 */
int run_derivative_unit_tests(void);

#endif // DERIVATIVE_UNIT_TESTS_H
