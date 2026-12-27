/**
 * @file softmax_call_unit_tests.h
 * @brief The tests of softmax: its results, and the calls that it refuses.
 */
#ifndef SOFTMAX_CALL_UNIT_TESTS_H
#define SOFTMAX_CALL_UNIT_TESTS_H

/**
 * Call softmax with each kind of scores and arrays, in the three precisions.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed, otherwise EXIT_FAILURE.
 */
int run_softmax_call_unit_tests(void);

#endif // SOFTMAX_CALL_UNIT_TESTS_H
