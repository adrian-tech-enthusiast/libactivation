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
 * @file activation_long_double.h
 * @brief The functions of activation.h for long doubles.
 *
 * Each function does what the one without the suffix l does, and that one says more about it. The
 * formulas and their sources stand there too.
 */

#ifndef ACTIVATION_LONG_DOUBLE_H
#define ACTIVATION_LONG_DOUBLE_H

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <num_long_double.h>
#include "activation_status_codes.h"

/**
 * Calculate the identity(x) value for a long double.
 *
 * @param long double x
 *   The long double value.
 *
 * @return long double
 *   The identity value.
 */
static inline long double activation_identityl(long double x) {
  return x;
}

/**
 * Calculate the ReLU(x) function value for a given long double.
 *
 * @param long double x
 *   The long double value.
 *
 * @return long double
 *   The ReLU value.
 */
static inline long double activation_relul(long double x) {
  // NaN isn't below 0, so it is given back.
  return (x <= 0) ? 0 : x;
}

/**
 * Calculate the sigmoid(x) value for a long double.
 *
 * @param long double x
 *   The long double value.
 *
 * @return long double
 *   The sigmoid value.
 */
static inline long double activation_sigmoidl(long double x) {
  if (x < 0) {
    long double exponential = expl(x);
    return exponential / (1 + exponential);
  }
  return 1 / (1 + expl(-x));
}

/**
 * Calculate the derivative of the sigmoid(x) function for the given long double.
 *
 * @param long double x
 *   The long double value.
 *
 * @return long double
 *   The derivative value of the sigmoid function for the given long double.
 */
static inline long double activation_sigmoid_derivativel(long double x) {
  long double size = fabsl(x);
  long double exponential = expl(-size);
  long double denominator = 1 + exponential;
  return exponential / (denominator * denominator);
}

/**
 * Calculate the derivative of the sigmoid out of its output, sigmoid(x), for a program that has
 * kept that one and not x.
 *
 * An output that is nearly 1 has lost digits of x, and so has the derivative. The one above has
 * them.
 *
 * @param long double output
 *   What activation_sigmoidl() has given.
 *
 * @return long double
 *   The derivative at that x: output * (1 - output).
 */
static inline long double activation_sigmoid_derivative_from_outputl(long double output) {
  return output * (1 - output);
}

/**
 * Calculate the tanh(x) value for a long double.
 *
 * @param long double x
 *   The long double value.
 *
 * @return long double
 *   The tanh value.
 */
static inline long double activation_tanhl(long double x) {
  return tanhl(x);
}

/**
 * Calculate the derivative of the tanh(x) function for the given long double.
 *
 * @param long double x
 *   The long double value.
 *
 * @return long double
 *   The derivative value of the tanh function for the given long double.
 */
static inline long double activation_tanh_derivativel(long double x) {
  return 4 * activation_sigmoid_derivativel(2 * x);
}

/**
 * Calculate the derivative of tanh out of its output, tanh(x), for a program that has kept that one
 * and not x.
 *
 * An output that is nearly 1 or -1 has lost digits of x, and so has the derivative. The one above
 * has them.
 *
 * @param long double output
 *   What activation_tanhl() has given.
 *
 * @return long double
 *   The derivative at that x: 1 - output^2.
 */
static inline long double activation_tanh_derivative_from_outputl(long double output) {
  return 1 - (output * output);
}

/**
 * Calculate the density of the standard normal distribution, exp(-x^2 / 2) / sqrt(2 * pi);
 * a part of the derivative of GELU.
 *
 * @param long double x
 *   The long double value.
 *
 * @return long double
 *   The density.
 */
static inline long double activation_internal_normal_densityl(long double x) {
  // ISO C's math.h has no pi, so sqrt(2 * pi) stands here. Its digits are enough for a long
  // double with the 64 bits of x86, and for one with 113 bits.
  long double sqrt_two_pi = 2.50662827463100050241576528481104525301L;
  long double squared_x = x * x;
  long double exponent = -0.5L * squared_x;
  return expl(exponent) / sqrt_two_pi;
}

/**
 * Calculate the GELU(x) value for a long double, and its derivative there.
 *
 * Both need the same erfc(), which takes most of the time, and this function calls it once.
 * The results are those of activation_gelul() and activation_gelu_derivativel().
 *
 * @param long double x
 *   The long double value.
 * @param long double *derivative_out
 *   Receives the derivative. NULL leaves it out.
 *
 * @return long double
 *   The GELU value.
 */
static inline long double activation_gelu_with_derivativel(long double x, long double *derivative_out) {
  // sqrt(2), with enough digits for a long double of 113 bits too.
  long double root_two = 1.41421356237309504880168872420969807857L;
  long double scaled_x = -x / root_two;

  // erfc(-x / sqrt(2)) is twice the normal distribution's probability below x.
  long double doubled_cdf = erfcl(scaled_x);
  if (derivative_out != NULL) {
    long double normal_cdf = 0.5L * doubled_cdf;
    long double normal_density = activation_internal_normal_densityl(x);
    *derivative_out = normal_cdf + num_weighl(x, normal_density);
  }
  long double half_x = 0.5L * x;
  return num_weighl(half_x, doubled_cdf);
}

/**
 * Calculate the GELU(x) value for a long double.
 *
 * @param long double x
 *   The long double value.
 *
 * @return long double
 *   The GELU value.
 */
static inline long double activation_gelul(long double x) {
  return activation_gelu_with_derivativel(x, NULL);
}

/**
 * Calculate the derivative of the GELU(x) function for the given long double.
 *
 * @param long double x
 *   The long double value.
 *
 * @return long double
 *   The derivative value of the GELU function for the given long double.
 */
static inline long double activation_gelu_derivativel(long double x) {
  long double derivative = 0.0L;
  (void)activation_gelu_with_derivativel(x, &derivative); // Only the derivative is asked for.
  return derivative;
}

/**
 * Tell whether a number is finite: only then is its difference to itself 0. isfinite() would take
 * an infinity of a long double for a finite number under Valgrind, which has no long double of its
 * own.
 *
 * @param long double x
 *   The number.
 *
 * @return bool
 *   true when it is; otherwise false, also for NaN.
 */
static inline bool activation_internal_is_finitel(long double x) {
  return x - x == 0;
}

/**
 * Write the exponential of each score, less the largest one; a step of activation_softmaxl().
 *
 * Without that difference, expl() overflows for a large score. With it, no exponential is
 * above 1, and the probabilities stay the same: Deep Learning, equation 6.33.
 *
 * @param long double largest
 *   The largest score.
 * @param const long double *scores
 *   The scores.
 * @param long double *exponentials_out
 *   Receives the exponentials.
 * @param size_t count
 *   How many there are.
 *
 * @return long double
 *   The sum of the exponentials.
 */
static inline long double activation_internal_write_exponentialsl(long double largest, const long double *scores, long double *exponentials_out, size_t count) {
  long double sum = 0.0L;
  for (size_t i = 0; i < count; i++) {
    exponentials_out[i] = expl(scores[i] - largest);
    sum += exponentials_out[i];
  }
  return sum;
}

/**
 * Divide each value by their sum, so that they add up to 1; a step of activation_softmaxl().
 *
 * @param long double sum
 *   Their sum.
 * @param long double *values
 *   The values, which are written over.
 * @param size_t count
 *   How many there are.
 */
static inline void activation_internal_divide_by_suml(long double sum, long double *values, size_t count) {
  for (size_t i = 0; i < count; i++) {
    values[i] /= sum;
  }
}

/**
 * Write NaN in the place of each probability; a step of activation_softmaxl().
 *
 * @param long double *probabilities_out
 *   Receives the NaN.
 * @param size_t count
 *   How many there are.
 */
static inline void activation_internal_write_nanl(long double *probabilities_out, size_t count) {
  for (size_t i = 0; i < count; i++) {
    probabilities_out[i] = (long double)NAN;
  }
}

/**
 * Turn scores into probabilities.
 *
 * A score may be -infinity: its probability is 0. The probabilities may take the place of the
 * scores.
 *
 * @param const long double *scores
 *   The scores.
 * @param long double *probabilities_out
 *   Receives the probabilities.
 * @param size_t count
 *   How many scores there are, at least 1.
 *
 * @return enum activation_status
 *   ACTIVATION_OK.
 *   ACTIVATION_BAD_ARGUMENT when a pointer is NULL, there is no score, or the two arrays share only
 *   a part of their values. Nothing is written then.
 *   ACTIVATION_NOT_FINITE when the scores have no answer: one is NaN or +infinity, or all are
 *   -infinity. Every probability is NaN then, so no old one stays there.
 */
static inline enum activation_status activation_softmaxl(const long double *scores, long double *probabilities_out, size_t count) {
  if (scores == NULL || probabilities_out == NULL || count == 0) {
    return ACTIVATION_BAD_ARGUMENT;
  }
  if (num_are_shiftedl(scores, probabilities_out, count)) {
    return ACTIVATION_BAD_ARGUMENT;
  }
  long double largest = num_largestl(scores, count);
  if (!activation_internal_is_finitel(largest)) {
    activation_internal_write_nanl(probabilities_out, count);
    return ACTIVATION_NOT_FINITE;
  }
  long double sum = activation_internal_write_exponentialsl(largest, scores, probabilities_out, count);
  activation_internal_divide_by_suml(sum, probabilities_out, count);
  return ACTIVATION_OK;
}

#endif // ACTIVATION_LONG_DOUBLE_H
