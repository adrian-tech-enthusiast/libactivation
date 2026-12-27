/**
 * @file helper_unit_tests.h
 * @brief The tests of the functions that softmax and GELU share with other libraries.
 */
#ifndef HELPER_UNIT_TESTS_H
#define HELPER_UNIT_TESTS_H

/**
 * Test activation_weigh(), activation_largest_score() and activation_arrays_are_shifted(),
 * in the three precisions.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed, otherwise EXIT_FAILURE.
 */
int run_helper_unit_tests(void);

#endif // HELPER_UNIT_TESTS_H
