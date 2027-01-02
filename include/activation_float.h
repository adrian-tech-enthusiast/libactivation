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
 * @file activation_float.h
 * @brief The functions of activation.h for floats.
 *
 * Each function does what the one without the suffix f does, and that one says more about it. The
 * formulas and their sources stand there too.
 */

#ifndef ACTIVATION_FLOAT_H
#define ACTIVATION_FLOAT_H

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <allocator_overlap.h>
#include <allocator_size.h>
#include <num_float.h>
#include "activation_status_codes.h"

/**
 * What libactivation assumes about the machine. A compiler that has it otherwise
 * stops here with the message.
 */
_Static_assert(FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128, "libactivation needs the usual float of 32 bits (IEEE 754): its results would be rounded in another way");

/**
 * Calculate the identity(x) value for a float.
 *
 * @param float x
 *   The float value.
 *
 * @return float
 *   The identity value.
 */
static inline float activation_identityf(float x) {
  return x;
}

/**
 * Calculate the ReLU(x) function value for a given float.
 *
 * @param float x
 *   The float value.
 *
 * @return float
 *   The ReLU value.
 */
static inline float activation_reluf(float x) {
  // NaN isn't below 0, so it is given back.
  return (x <= 0) ? 0 : x;
}

/**
 * Calculate the sigmoid(x) value for a float.
 *
 * @param float x
 *   The float value.
 *
 * @return float
 *   The sigmoid value.
 */
static inline float activation_sigmoidf(float x) {
  if (x < 0) {
    float exponential = expf(x);
    return exponential / (1 + exponential);
  }
  return 1 / (1 + expf(-x));
}

/**
 * Calculate the derivative of the sigmoid(x) function for the given float.
 *
 * @param float x
 *   The float value.
 *
 * @return float
 *   The derivative value of the sigmoid function for the given float.
 */
static inline float activation_sigmoid_derivativef(float x) {
  float size = fabsf(x);
  float exponential = expf(-size);
  float denominator = 1 + exponential;
  return exponential / (denominator * denominator);
}

/**
 * Calculate the derivative of the sigmoid out of its output, sigmoid(x), for a program that has
 * kept that one and not x.
 *
 * An output that is nearly 1 has lost digits of x, and so has the derivative. The one above has
 * them.
 *
 * @param float output
 *   What activation_sigmoidf() has given.
 *
 * @return float
 *   The derivative at that x: output * (1 - output).
 */
static inline float activation_sigmoid_derivative_from_outputf(float output) {
  return output * (1 - output);
}

/**
 * Calculate the tanh(x) value for a float.
 *
 * @param float x
 *   The float value.
 *
 * @return float
 *   The tanh value.
 */
static inline float activation_tanhf(float x) {
  return tanhf(x);
}

/**
 * Calculate the derivative of the tanh(x) function for the given float.
 *
 * @param float x
 *   The float value.
 *
 * @return float
 *   The derivative value of the tanh function for the given float.
 */
static inline float activation_tanh_derivativef(float x) {
  return 4 * activation_sigmoid_derivativef(2 * x);
}

/**
 * Calculate the derivative of tanh out of its output, tanh(x), for a program that has kept that one
 * and not x.
 *
 * An output that is nearly 1 or -1 has lost digits of x, and so has the derivative. The one above
 * has them.
 *
 * @param float output
 *   What activation_tanhf() has given.
 *
 * @return float
 *   The derivative at that x: 1 - output^2.
 */
static inline float activation_tanh_derivative_from_outputf(float output) {
  return 1 - (output * output);
}

/**
 * Calculate the density of the standard normal distribution, exp(-x^2 / 2) / sqrt(2 * pi);
 * a part of the derivative of GELU.
 *
 * @param float x
 *   The float value.
 *
 * @return float
 *   The density.
 */
static inline float activation_internal_normal_densityf(float x) {
  // ISO C's math.h has no pi, so sqrt(2 * pi) stands here, correctly rounded to a float.
  float sqrt_two_pi = 2.50662827F;
  float squared_x = x * x;
  float exponent = -0.5F * squared_x;
  return expf(exponent) / sqrt_two_pi;
}

/**
 * Calculate twice the normal distribution's probability below x, which is erfc(-x / sqrt(2)); a
 * part of GELU and of its derivative.
 *
 * @param float x
 *   The float value.
 *
 * @return float
 *   Twice the probability.
 */
static inline float activation_internal_doubled_normal_cdff(float x) {
  // sqrt(2), correctly rounded to a float.
  float root_two = 1.41421356F;
  float scaled_x = -x / root_two;
  return erfcf(scaled_x);
}

/**
 * Calculate the derivative of GELU from a probability that is known already.
 *
 * @param float x
 *   The float value.
 * @param float doubled_cdf
 *   What activation_internal_doubled_normal_cdff() gives for x.
 *
 * @return float
 *   The derivative.
 */
static inline float activation_internal_gelu_derivativef(float x, float doubled_cdf) {
  float normal_cdf = 0.5F * doubled_cdf;
  float normal_density = activation_internal_normal_densityf(x);
  return normal_cdf + num_weighf(x, normal_density);
}

/**
 * Calculate the GELU(x) value for a float, and its derivative there.
 *
 * Both need the same erfc(), which takes most of the time, and this function calls it once.
 * The results are those of activation_geluf() and activation_gelu_derivativef().
 *
 * @param float x
 *   The float value.
 * @param float *derivative_out
 *   Receives the derivative. NULL leaves it out.
 *
 * @return float
 *   The GELU value.
 */
static inline float activation_gelu_with_derivativef(float x, float *derivative_out) {
  float doubled_cdf = activation_internal_doubled_normal_cdff(x);
  if (derivative_out != NULL) {
    *derivative_out = activation_internal_gelu_derivativef(x, doubled_cdf);
  }
  float half_x = 0.5F * x;
  return num_weighf(half_x, doubled_cdf);
}

/**
 * Calculate the GELU(x) value for a float.
 *
 * @param float x
 *   The float value.
 *
 * @return float
 *   The GELU value.
 */
static inline float activation_geluf(float x) {
  return activation_gelu_with_derivativef(x, NULL);
}

/**
 * Calculate the derivative of the GELU(x) function for the given float.
 *
 * @param float x
 *   The float value.
 *
 * @return float
 *   The derivative value of the GELU function for the given float.
 */
static inline float activation_gelu_derivativef(float x) {
  float doubled_cdf = activation_internal_doubled_normal_cdff(x);
  return activation_internal_gelu_derivativef(x, doubled_cdf);
}

/**
 * Write the exponential of each score, less the largest one; a step of activation_softmaxf().
 *
 * Without that difference, expf() overflows for a large score. With it, no exponential is
 * above 1, and the probabilities stay the same: Deep Learning, equation 6.33.
 *
 * @param float largest
 *   The largest score.
 * @param const float *scores
 *   The scores.
 * @param float *exponentials_out
 *   Receives the exponentials.
 * @param size_t count
 *   How many there are.
 *
 * @return double
 *   The sum of the exponentials. A float would lose too much of it for a million scores.
 */
static inline double activation_internal_write_exponentialsf(float largest, const float *scores, float *exponentials_out, size_t count) {
  double sum = 0.0;
  for (size_t i = 0; i < count; i++) {
    exponentials_out[i] = expf(scores[i] - largest);
    sum += (double)exponentials_out[i];
  }
  return sum;
}

/**
 * Divide each value by their sum, so that they add up to 1; a step of activation_softmaxf().
 *
 * @param double sum
 *   Their sum.
 * @param float *values
 *   The values, which are written over.
 * @param size_t count
 *   How many there are.
 */
static inline void activation_internal_divide_by_sumf(double sum, float *values, size_t count) {
  for (size_t i = 0; i < count; i++) {
    double share = (double)values[i] / sum;
    values[i] = (float)share;
  }
}

/**
 * Tell whether softmax can take two arrays: both are there, they can have so many values, and they
 * share all of them or none; a step of activation_softmaxf().
 *
 * @param const float *scores
 *   The scores.
 * @param const float *probabilities_out
 *   The place for the probabilities.
 * @param size_t count
 *   How many of each there are.
 *
 * @return bool
 *   true when it can; otherwise false.
 */
static inline bool activation_internal_can_takef(const float *scores, const float *probabilities_out, size_t count) {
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
 * @param const float *scores
 *   The scores.
 * @param float *probabilities_out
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
static inline enum activation_status activation_softmaxf(const float *scores, float *probabilities_out, size_t count) {
  if (!activation_internal_can_takef(scores, probabilities_out, count)) {
    return ACTIVATION_BAD_ARGUMENT;
  }
  float largest = num_largestf(scores, count);
  if (!num_is_finitef(largest)) {
    num_fillf((float)NAN, probabilities_out, count);
    return ACTIVATION_NOT_FINITE;
  }
  double sum = activation_internal_write_exponentialsf(largest, scores, probabilities_out, count);
  activation_internal_divide_by_sumf(sum, probabilities_out, count);
  return ACTIVATION_OK;
}

#endif // ACTIVATION_FLOAT_H
