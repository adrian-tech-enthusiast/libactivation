/**
 * @file gelu_unit_tests.h
 * @brief The tests of the functions that give GELU and its derivative in one call.
 */

#ifndef GELU_UNIT_TESTS_H
#define GELU_UNIT_TESTS_H

/**
 * Compare them with the functions that give one of the two, in the three precisions.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed, otherwise EXIT_FAILURE.
 */
int run_gelu_unit_tests(void);

#endif // GELU_UNIT_TESTS_H
