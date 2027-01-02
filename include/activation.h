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
 * @file activation.h
 * @brief The activation functions of neural networks.
 *
 * There are six of them, and each one is a part of this header: the identity, ReLU, the sigmoid,
 * tanh and GELU take one number, and softmax takes an array. Beside the sigmoid, tanh and GELU
 * stand their derivatives, which the training of a network needs.
 *
 * A function that takes one number can't fail. It gives NaN for NaN. An infinity is allowed, and
 * gives what the function comes closer and closer to on that side. Only softmax can refuse a call,
 * and it says why: activation_status_codes.h has every answer.
 *
 * All of them are static inline: they are small and called often, so the compiler can place their
 * code where they are called. A function with internal in its name is a step of another one, and
 * can change in each version. Every other function is for callers.
 *
 * The same functions for float are in activation_float.h, and those for long double in
 * activation_long_double.h. This header doesn't include them, because most programs calculate with
 * double alone.
 *
 * No function keeps a state, so several threads can use them at the same time. Only exp() and
 * erfc() of the C library leave a trace: they may set errno and the floating-point flags of their
 * thread when a result is too small for its type.
 *
 * @see https://www.deeplearningbook.org
 *   Goodfellow, I., Bengio, Y. and Courville, A. (2016). Deep Learning. MIT Press.
 * @see https://www.cs.toronto.edu/~fritz/absps/reluICML.pdf
 *   Nair, V. and Hinton, G. E. (2010). Rectified Linear Units Improve Restricted
 *   Boltzmann Machines. International Conference on Machine Learning.
 * @see https://arxiv.org/abs/1606.08415
 *   Hendrycks, D. and Gimpel, K. (2016). Gaussian Error Linear Units (GELUs).
 */

#ifndef ACTIVATION_H
#define ACTIVATION_H

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <allocator_overlap.h>
#include <allocator_size.h>
#include <num.h>
#include "activation_status_codes.h"

/**
 * What libactivation assumes about the machine. A compiler that has it otherwise
 * stops here with the message.
 */
_Static_assert(DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024, "libactivation needs the usual double of 64 bits (IEEE 754): its results would be rounded in another way");

/**
 * An activation function that takes one number, such as activation_tanh, for a program that lets
 * its caller choose one.
 *
 * @param double x
 *   The number.
 *
 * @return double
 *   The value of the function.
 */
typedef double (*activation_function)(double x);

/**
 * The identity function.
 *
 * 1. Definition:
 *    identity(x) = x
 *
 * It stands where a program wants an activation function, and a layer has none.
 */

/**
 * Calculate the identity(x) value for a double.
 *
 * @param double x
 *   The double value.
 *
 * @return double
 *   The identity value.
 */
static inline double activation_identity(double x) {
  return x;
}

/**
 * Rectified Linear Unit (ReLU) function.
 *
 * 1. Definition:
 *    ReLU(x) = max(0, x)
 *
 * It has no function for its derivative, which is 1 above 0 and 0 below it. At 0 there is
 * none, and most networks take 0 there.
 *
 * @see https://www.cs.toronto.edu/~fritz/absps/reluICML.pdf
 *   Nair and Hinton (2010), section 4: y = max(0, x), without the noise that section
 *   2 adds.
 */

/**
 * Calculate the ReLU(x) function value for a given double.
 *
 * @param double x
 *   The double value.
 *
 * @return double
 *   The ReLU value.
 */
static inline double activation_relu(double x) {
  // NaN isn't below 0, so it is given back.
  return (x <= 0) ? 0 : x;
}

/**
 * Sigmoid Function.
 *
 * The Sigmoid function maps any value from its domain to a number within the
 * range of 0 to 1.
 *
 * 1. Definition:
 *    sigmoid(x) = 1 / (1 + exp(-x))
 *
 * 2. Derivative Definition:
 *    sigmoid'(x) = sigmoid(x) * (1 - sigmoid(x)) = exp(-|x|) / (1 + exp(-|x|))^2
 *
 * The derivative is calculated in its second form. The first one loses its digits for a
 * large x, where 1 - sigmoid(x) is the difference of two nearly equal numbers. The second
 * one may take |x|, because the derivative is the same on both sides of 0.
 *
 * A result is rounded to exactly 1 above about x = 37 for a double and 17 for a float. For a
 * long double it is about 45 with the 64 bits of x86, and about 78 with 113 bits.
 *
 * Below 0 it is calculated as exp(x) / (1 + exp(x)). This is the same number, and exp(-x) would
 * be too large for its type far below 0. So a result is 0 only when it is too small for its type
 * itself: below about -745 for a double, -103 for a float and -11399 for a long double.
 *
 * @see https://www.deeplearningbook.org/contents/prob.html
 *   Deep Learning, section 3.10: equation 3.30, and 3.34 for the derivative.
 */

/**
 * Calculate the sigmoid(x) value for a double.
 *
 * @param double x
 *   The double value.
 *
 * @return double
 *   The sigmoid value.
 */
static inline double activation_sigmoid(double x) {
  if (x < 0) {
    double exponential = exp(x);
    return exponential / (1 + exponential);
  }
  return 1 / (1 + exp(-x));
}

/**
 * Calculate the derivative of the sigmoid(x) function for the given double.
 *
 * @param double x
 *   The double value.
 *
 * @return double
 *   The derivative value of the sigmoid function for the given double.
 */
static inline double activation_sigmoid_derivative(double x) {
  double size = fabs(x);
  double exponential = exp(-size);
  double denominator = 1 + exponential;
  return exponential / (denominator * denominator);
}

/**
 * Calculate the derivative of the sigmoid out of its output, sigmoid(x), for a program that has
 * kept that one and not x.
 *
 * An output that is nearly 1 has lost digits of x, and so has the derivative. The one above has
 * them.
 *
 * @param double output
 *   What activation_sigmoid() has given.
 *
 * @return double
 *   The derivative at that x: output * (1 - output).
 */
static inline double activation_sigmoid_derivative_from_output(double output) {
  return output * (1 - output);
}

/**
 * Hyperbolic Tangent Function.
 *
 * tanh(x) is a nonlinear activation function, with its center at 0 and
 * its value ranging between -1 and 1.
 *
 * 1. Definition:
 *    tanh(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x))
 *
 * 2. Derivative Definition:
 *    tanh'(x) = 1 - tanh(x)^2 = 4 * sigmoid'(2 * x)
 *
 * The value is the one of tanh() in math.h, which keeps its digits near 0 too. The
 * derivative is calculated in its second form, because 1 - tanh(x)^2 loses its digits
 * where tanh(x) is nearly 1 or -1.
 *
 * @see https://www.deeplearningbook.org/contents/mlp.html
 *   Deep Learning, section 6.3.2: tanh as an activation function, equation 6.39.
 * @see https://dlmf.nist.gov/4.28
 *   NIST Digital Library of Mathematical Functions, section 4.28: the definition, by the
 *   equations 4.28.1, 4.28.2 and 4.28.4.
 */

/**
 * Calculate the tanh(x) value for a double.
 *
 * @param double x
 *   The double value.
 *
 * @return double
 *   The tanh value.
 */
static inline double activation_tanh(double x) {
  return tanh(x);
}

/**
 * Calculate the derivative of the tanh(x) function for the given double.
 *
 * @param double x
 *   The double value.
 *
 * @return double
 *   The derivative value of the tanh function for the given double.
 */
static inline double activation_tanh_derivative(double x) {
  return 4 * activation_sigmoid_derivative(2 * x);
}

/**
 * Calculate the derivative of tanh out of its output, tanh(x), for a program that has kept that one
 * and not x.
 *
 * An output that is nearly 1 or -1 has lost digits of x, and so has the derivative. The one above
 * has them.
 *
 * @param double output
 *   What activation_tanh() has given.
 *
 * @return double
 *   The derivative at that x: 1 - output^2.
 */
static inline double activation_tanh_derivative_from_output(double output) {
  return 1 - (output * output);
}

/**
 * Gaussian Error Linear Unit (GELU) function.
 *
 * The GELU function scales an input by the standard normal cumulative
 * probability below it. It is a smooth alternative to ReLU: a large positive
 * input passes through almost unchanged, a large negative input is scaled to
 * zero, and inputs near zero are smoothed.
 *
 * 1. Definition:
 *    gelu(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
 *
 * 2. Derivative Definition:
 *    gelu'(x) = Phi(x) + x * phi(x)
 *
 * where Phi is the standard normal cumulative distribution function (CDF) and
 * phi is the standard normal probability density function (PDF):
 *
 *    Phi(x) = 0.5 * erfc(-x / sqrt(2))
 *    phi(x) = exp(-x^2 / 2) / sqrt(2 * pi)
 *
 * Phi is evaluated with erfc rather than as 0.5 * (1 + erf(x / sqrt(2))): in
 * the left tail erf rounds to -1 and the sum cancels to 0 (below about x = -8 in
 * double, where GELU is still nonzero but tiny). With erfc, about 12 digits are left
 * at x = -37 for a double, and 4 at x = -13 for a float: that far out, the rounding
 * of x / sqrt(2) is all that costs digits. The derivative loses fewer, by the rounding
 * of x^2: below x = -32, its error is up to about 260 epsilons for a double.
 *
 * This is the exact form. The approximations of the same paper, with tanh and with the
 * sigmoid, give slightly other numbers.
 *
 * @see https://arxiv.org/abs/1606.08415
 *   Hendrycks and Gimpel (2016), section 2: GELU(x) = x * Phi(x).
 */

/**
 * Calculate the density of the standard normal distribution, exp(-x^2 / 2) / sqrt(2 * pi);
 * a part of the derivative of GELU.
 *
 * @param double x
 *   The double value.
 *
 * @return double
 *   The density.
 */
static inline double activation_internal_normal_density(double x) {
  // ISO C's math.h has no pi, so sqrt(2 * pi) stands here, correctly rounded to a double.
  double sqrt_two_pi = 2.5066282746310005;
  double squared_x = x * x;
  double exponent = -0.5 * squared_x;
  return exp(exponent) / sqrt_two_pi;
}

/**
 * Calculate twice the normal distribution's probability below x, which is erfc(-x / sqrt(2)); a
 * part of GELU and of its derivative.
 *
 * @param double x
 *   The double value.
 *
 * @return double
 *   Twice the probability.
 */
static inline double activation_internal_doubled_normal_cdf(double x) {
  // sqrt(2), correctly rounded to a double.
  double root_two = 1.4142135623730951;
  double scaled_x = -x / root_two;
  return erfc(scaled_x);
}

/**
 * Calculate the derivative of GELU from a probability that is known already.
 *
 * @param double x
 *   The double value.
 * @param double doubled_cdf
 *   What activation_internal_doubled_normal_cdf() gives for x.
 *
 * @return double
 *   The derivative.
 */
static inline double activation_internal_gelu_derivative(double x, double doubled_cdf) {
  double normal_cdf = 0.5 * doubled_cdf;
  double normal_density = activation_internal_normal_density(x);
  return normal_cdf + num_weigh(x, normal_density);
}

/**
 * Calculate the GELU(x) value for a double, and its derivative there.
 *
 * Both need the same erfc(), which takes most of the time, and this function calls it once.
 * The results are those of activation_gelu() and activation_gelu_derivative().
 *
 * @param double x
 *   The double value.
 * @param double *derivative_out
 *   Receives the derivative. NULL leaves it out.
 *
 * @return double
 *   The GELU value.
 */
static inline double activation_gelu_with_derivative(double x, double *derivative_out) {
  double doubled_cdf = activation_internal_doubled_normal_cdf(x);
  if (derivative_out != NULL) {
    *derivative_out = activation_internal_gelu_derivative(x, doubled_cdf);
  }
  double half_x = 0.5 * x;
  return num_weigh(half_x, doubled_cdf);
}

/**
 * Calculate the GELU(x) value for a double.
 *
 * @param double x
 *   The double value.
 *
 * @return double
 *   The GELU value.
 */
static inline double activation_gelu(double x) {
  return activation_gelu_with_derivative(x, NULL);
}

/**
 * Calculate the derivative of the GELU(x) function for the given double.
 *
 * @param double x
 *   The double value.
 *
 * @return double
 *   The derivative value of the GELU function for the given double.
 */
static inline double activation_gelu_derivative(double x) {
  double doubled_cdf = activation_internal_doubled_normal_cdf(x);
  return activation_internal_gelu_derivative(x, doubled_cdf);
}

/**
 * Softmax Function.
 *
 * It turns scores into probabilities: each one is the share of its score's exponential in the
 * sum of all exponentials. So none is negative, and they add up to 1. A score that is far
 * below the largest one gets exactly 0.
 *
 * 1. Definition:
 *    softmax(x)_i = exp(x_i) / (exp(x_1) + ... + exp(x_n))
 *
 * A network that chooses between several categories ends with it: one score for each of them.
 * It has no function for its derivative, because the training needs only the one of the loss:
 * with the cross-entropy, that is each probability less its target.
 *
 * @see https://www.deeplearningbook.org/contents/mlp.html
 *   Deep Learning, section 6.2.2.3: equation 6.29, calculated as equation 6.33.
 */

/**
 * Write the exponential of each score, less the largest one; a step of activation_softmax().
 *
 * Without that difference, exp() overflows for a large score. With it, no exponential is
 * above 1, and the probabilities stay the same: Deep Learning, equation 6.33.
 *
 * @param double largest
 *   The largest score.
 * @param const double *scores
 *   The scores.
 * @param double *exponentials_out
 *   Receives the exponentials.
 * @param size_t count
 *   How many there are.
 *
 * @return double
 *   The sum of the exponentials.
 */
static inline double activation_internal_write_exponentials(double largest, const double *scores, double *exponentials_out, size_t count) {
  double sum = 0.0;
  for (size_t i = 0; i < count; i++) {
    exponentials_out[i] = exp(scores[i] - largest);
    sum += exponentials_out[i];
  }
  return sum;
}

/**
 * Divide each value by their sum, so that they add up to 1; a step of activation_softmax().
 *
 * @param double sum
 *   Their sum.
 * @param double *values
 *   The values, which are written over.
 * @param size_t count
 *   How many there are.
 */
static inline void activation_internal_divide_by_sum(double sum, double *values, size_t count) {
  for (size_t i = 0; i < count; i++) {
    values[i] /= sum;
  }
}

/**
 * Tell whether softmax can take two arrays: both are there, they can have so many values, and they
 * share all of them or none; a step of activation_softmax().
 *
 * @param const double *scores
 *   The scores.
 * @param const double *probabilities_out
 *   The place for the probabilities.
 * @param size_t count
 *   How many of each there are.
 *
 * @return bool
 *   true when it can; otherwise false.
 */
static inline bool activation_internal_can_take(const double *scores, const double *probabilities_out, size_t count) {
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
 * @param const double *scores
 *   The scores.
 * @param double *probabilities_out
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
static inline enum activation_status activation_softmax(const double *scores, double *probabilities_out, size_t count) {
  if (!activation_internal_can_take(scores, probabilities_out, count)) {
    return ACTIVATION_BAD_ARGUMENT;
  }
  double largest = num_largest(scores, count);
  if (!num_is_finite(largest)) {
    num_fill((double)NAN, probabilities_out, count);
    return ACTIVATION_NOT_FINITE;
  }
  double sum = activation_internal_write_exponentials(largest, scores, probabilities_out, count);
  activation_internal_divide_by_sum(sum, probabilities_out, count);
  return ACTIVATION_OK;
}

#endif // ACTIVATION_H
