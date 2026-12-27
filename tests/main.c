/**
 * @file main.c
 * @brief Run all unit tests of libactivation.
 */

#include <stddef.h>
#include <test.h>
#include "gelu_unit_tests.h"
#include "known_value_unit_tests.h"
#include "shared_function_unit_tests.h"
#include "softmax_unit_tests.h"

/**
 * The groups of tests, in the order in which they run.
 */
static const struct unit_test_group groups[] = {
  {"the functions of one number", run_known_value_unit_tests},
  {"GELU and its derivative in one call", run_gelu_unit_tests},
  {"the functions that softmax and GELU share with other libraries", run_shared_function_unit_tests},
  {"softmax", run_softmax_unit_tests},
};

/**
 * Run every group.
 *
 * @return int
 *   EXIT_SUCCESS when all of them pass; otherwise EXIT_FAILURE.
 */
int main(void) {
  return unit_test_run_groups(groups, sizeof(groups) / sizeof(groups[0]), NULL, NULL);
}
