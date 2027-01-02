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
 * @file activation_status_codes.h
 * @brief Everything that activation_softmax() can answer, and a sentence for each answer.
 */

#ifndef ACTIVATION_STATUS_CODES_H
#define ACTIVATION_STATUS_CODES_H

/**
 * How a call ended.
 */
enum activation_status {

  /**
   * It worked.
   */
  ACTIVATION_OK = 0,

  /**
   * The call is wrong: a pointer is NULL, a count is 0 or too large for any array, such as one that
   * went below 0, or two arrays share only a part of their values. Nothing is written.
   */
  ACTIVATION_BAD_ARGUMENT = 1,

  /**
   * The scores have no answer: one is NaN or +infinity, or all are -infinity. Every result is NaN.
   */
  ACTIVATION_NOT_FINITE = 2,
};

/**
 * Give the sentence for a status, for a message of the program.
 *
 * @param enum activation_status status
 *   The status.
 *
 * @return const char*
 *   The sentence, in English and with its point. It stays as long as the program. A number that
 *   is no status has a sentence too, so the answer is never NULL.
 */
static inline const char* activation_status_text(enum activation_status status) {
  switch (status) {
    case ACTIVATION_OK:
      return "It worked.";
    case ACTIVATION_BAD_ARGUMENT:
      return "The call is wrong: a pointer is NULL, a count is 0 or too large for any array, or two arrays share only a part of their values.";
    case ACTIVATION_NOT_FINITE:
      return "The scores have no answer: one is NaN or +infinity, or all are -infinity.";
    default:
      return "This number is no status of libactivation.";
  }
}

#endif // ACTIVATION_STATUS_CODES_H
