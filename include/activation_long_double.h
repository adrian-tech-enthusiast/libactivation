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
#include <allocator_overlap.h>
#include <allocator_size.h>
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
 * Calculate twice the normal distribution's probability below x, which is erfc(-x / sqrt(2)); a
 * part of GELU and of its derivative.
 *
 * @param long double x
 *   The long double value.
 *
 * @return long double
 *   Twice the probability.
 */
static inline long double activation_internal_doubled_normal_cdfl(long double x) {
  // sqrt(2), with enough digits for a long double of 113 bits too.
  long double root_two = 1.41421356237309504880168872420969807857L;
  long double scaled_x = -x / root_two;
  return erfcl(scaled_x);
}

/**
 * Calculate the derivative of GELU from a probability that is known already.
 *
 * @param long double x
 *   The long double value.
 * @param long double doubled_cdf
 *   What activation_internal_doubled_normal_cdfl() gives for x.
 *
 * @return long double
 *   The derivative.
 */
static inline long double activation_internal_gelu_derivativel(long double x, long double doubled_cdf) {
  long double normal_cdf = 0.5L * doubled_cdf;
  long double normal_density = activation_internal_normal_densityl(x);
  return normal_cdf + num_weighl(x, normal_density);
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
  long double doubled_cdf = activation_internal_doubled_normal_cdfl(x);
  if (derivative_out != NULL) {
    *derivative_out = activation_internal_gelu_derivativel(x, doubled_cdf);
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
  long double doubled_cdf = activation_internal_doubled_normal_cdfl(x);
  return activation_internal_gelu_derivativel(x, doubled_cdf);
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
 * Tell whether softmax can take two arrays: both are there, they can have so many values, and they
 * share all of them or none; a step of activation_softmaxl().
 *
 * @param const long double *scores
 *   The scores.
 * @param const long double *probabilities_out
 *   The place for the probabilities.
 * @param size_t count
 *   How many of each there are.
 *
 * @return bool
 *   true when it can; otherwise false.
 */
static inline bool activation_internal_can_takel(const long double *scores, const long double *probabilities_out, size_t count) {
  if (scores == NULL || probabilities_out == NULL || count == 0) {
    return false;
  }
  if (!allocator_is_possible(count, sizeof(*scores))) {
    return false;
  }
  size_t size = count * sizeof(*scores);
  return scores == probabilities_out || !allocator_are_overlapping(scores, size, probabilities_out, size);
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
 *   ACTIVATION_BAD_ARGUMENT when a pointer is NULL, there is no score or more than an array can
 *   have, or the two arrays share only a part of their values. Nothing is written then.
 *   ACTIVATION_NOT_FINITE when the scores have no answer: one is NaN or +infinity, or all are
 *   -infinity. Every probability is NaN then, so no old one stays there.
 */
static inline enum activation_status activation_softmaxl(const long double *scores, long double *probabilities_out, size_t count) {
  if (!activation_internal_can_takel(scores, probabilities_out, count)) {
    return ACTIVATION_BAD_ARGUMENT;
  }
  long double largest = num_largestl(scores, count);
  if (!num_is_finitel(largest)) {
    num_filll((long double)NAN, probabilities_out, count);
    return ACTIVATION_NOT_FINITE;
  }
  long double sum = activation_internal_write_exponentialsl(largest, scores, probabilities_out, count);
  activation_internal_divide_by_suml(sum, probabilities_out, count);
  return ACTIVATION_OK;
}

#endif // ACTIVATION_LONG_DOUBLE_H
