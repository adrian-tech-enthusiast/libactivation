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
 * @file function_types.h
 * @brief The types of the functions of one number, for the tables of the tests.
 */

#ifndef FUNCTION_TYPES_H
#define FUNCTION_TYPES_H

/**
 * A function of one number, for double.
 *
 * @param double x
 *   The number.
 *
 * @return double
 *   The result.
 */
typedef double (*double_function)(double x);

/**
 * The same for float.
 *
 * @param float x
 *   The number.
 *
 * @return float
 *   The result.
 */
typedef float (*float_function)(float x);

/**
 * The same for long double.
 *
 * @param long double x
 *   The number.
 *
 * @return long double
 *   The result.
 */
typedef long double (*long_double_function)(long double x);

#endif // FUNCTION_TYPES_H
