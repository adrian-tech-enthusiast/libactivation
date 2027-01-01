/*
  +----------------------------------------------------------------------+
  | Copyright 2024-2026 Adrián Morelos                                   |
  +----------------------------------------------------------------------+
  | This source file is subject to the Apache License 2.0 that is        |
  | bundled with this package in the file LICENSE, and is available      |
  | through the World Wide Web at                                        |
  | <https://www.apache.org/licenses/LICENSE-2.0>.                       |
  |                                                                      |
  | SPDX-License-Identifier: Apache-2.0                                  |
  +----------------------------------------------------------------------+
  | Author: Adrián Morelos <https://github.com/adrian-tech-enthusiast>   |
  +----------------------------------------------------------------------+
*/

/**
 * @file main.c
 * @brief Run all unit tests of libactivation.
 */

#include <stddef.h>
#include <test.h>
#include "derivative_unit_tests.h"
#include "gelu_unit_tests.h"
#include "known_value_unit_tests.h"
#include "softmax_unit_tests.h"
#include "status_unit_tests.h"

/**
 * The groups of tests, in the order in which they run.
 */
static const struct unit_test_group groups[] = {
  {"the functions of one number", run_known_value_unit_tests, NULL},
  {"the derivatives and the slopes of their functions", run_derivative_unit_tests, NULL},
  {"GELU and its derivative in one call", run_gelu_unit_tests, NULL},
  {"softmax", run_softmax_unit_tests, NULL},
  {"the sentences for the statuses", run_status_unit_tests, NULL},
};

/**
 * Run every group.
 *
 * @return int
 *   EXIT_SUCCESS when all of them pass; otherwise EXIT_FAILURE.
 */
int main(void) {
  return unit_test_run_groups(groups, sizeof(groups) / sizeof(groups[0]));
}
