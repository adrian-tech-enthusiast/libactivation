/**
 * @file shared_function_unit_tests.h
 * @brief The tests of the functions that softmax and GELU share with other libraries.
 */

#ifndef SHARED_FUNCTION_UNIT_TESTS_H
#define SHARED_FUNCTION_UNIT_TESTS_H

/**
 * Test activation_weigh(), activation_largest_score() and activation_arrays_are_shifted(),
 * in the three precisions.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed, otherwise EXIT_FAILURE.
 */
int run_shared_function_unit_tests(void);

#endif // SHARED_FUNCTION_UNIT_TESTS_H
