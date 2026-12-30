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
 * @file known_value_unit_tests.h
 * @brief The tests of the functions that take one number.
 */

#ifndef KNOWN_VALUE_UNIT_TESTS_H
#define KNOWN_VALUE_UNIT_TESTS_H

/**
 * Compare each function with values that are known, in the three precisions.
 *
 * @return int
 *   EXIT_SUCCESS when every check passed, otherwise EXIT_FAILURE.
 */
int run_known_value_unit_tests(void);

#endif // KNOWN_VALUE_UNIT_TESTS_H
