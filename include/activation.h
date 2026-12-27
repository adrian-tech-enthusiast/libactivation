/**
 * @file activation.h
 * @brief The activation functions of neural networks.
 *
 * Each function comes for double, for float with the suffix f, and for long double with the
 * suffix l. All of them are static inline: they are small and called often, so the compiler
 * can place their code where they are called.
 *
 * A function that takes one number gives NaN for NaN. An infinity is allowed, and gives what
 * the function comes closer and closer to on that side.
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
#include <stddef.h>

/**
 * What libactivation assumes about the machine. A compiler that has it otherwise
 * stops here with the message.
 */
_Static_assert(FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128, "libactivation needs the usual float of 32 bits (IEEE 754): its results would be rounded in another way");
_Static_assert(DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024, "libactivation needs the usual double of 64 bits (IEEE 754): its results would be rounded in another way");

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
 * long double it is about 45 with the 64 bits of x86, and about 78 with 113 bits. It is 0
 * below about -709, -88 and -11356, where exp(-x) overflows.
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
 * Calculate the sigmoid(x) value for a float.
 *
 * @param float x
 *   The float value.
 *
 * @return float
 *   The sigmoid value.
 */
static inline float activation_sigmoidf(float x) {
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
 * Calculate the sigmoid(x) value for a long double.
 *
 * @param long double x
 *   The long double value.
 *
 * @return long double
 *   The sigmoid value.
 */
static inline long double activation_sigmoidl(long double x) {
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
 *   Deep Learning, section 6.2.2.3: equation 6.29, computed as equation 6.33.
 */

/**
 * Tell whether one array begins inside the other one, but not at the same place.
 *
 * A function that writes its results into an array of the caller refuses such a pair, as
 * activation_softmax() does. When the output begins inside the input, a result is written over a
 * value that is still needed. When the input begins inside the output, each value was read
 * before, and only the input of the caller is lost.
 *
 * It compares the addresses one after the other, because C puts two addresses in an order
 * only inside one array. So the time grows with the length.
 *
 * @param const double *x
 *   The values that are read. NULL isn't allowed.
 * @param const double *output
 *   The place for the results. NULL isn't allowed.
 * @param int len
 *   How many there are of each.
 *
 * @return int
 *   1 when it does; otherwise 0, also for one array in the place of both, and for two that
 *   stand side by side.
 */
static inline int activation_arrays_are_shifted(const double *x, const double *output, int len) {
  for (int i = 1; i < len; i++) {
    if (&x[i] == output || &output[i] == x) {
      return 1;
    }
  }
  return 0;
}

/**
 * Give the largest of some values, or NaN when one of them is NaN.
 *
 * So one look at the result tells whether softmax has an answer for them, as in
 * activation_softmax(): it's finite when no value is NaN or +infinity, and at least one isn't
 * -infinity.
 *
 * @param const double *x
 *   The values. NULL isn't allowed.
 * @param int len
 *   How many there are. Less than 1 isn't allowed.
 *
 * @return double
 *   The largest one, or NaN.
 */
static inline double activation_largest_score(const double *x, int len) {
  double largest = x[0];
  for (int i = 1; i < len; i++) {
    // No score is above NaN, so NaN stays once it is there.
    if (x[i] > largest || isnan(x[i])) {
      largest = x[i];
    }
  }
  return largest;
}

/**
 * Write the exponential of each score, less the largest one; a step of activation_softmax(). It isn't
 * for callers, and it can change in each version.
 *
 * Without that difference, exp() overflows for a large score. With it, no exponential is
 * above 1, and the probabilities stay the same: Deep Learning, equation 6.33.
 *
 * @param const double *x
 *   The scores.
 * @param double largest
 *   The largest one of them.
 * @param double *output
 *   The place for the exponentials.
 * @param int len
 *   How many there are.
 *
 * @return double
 *   The sum of the exponentials.
 */
static inline double activation_internal_write_exponentials(const double *x, double largest, double *output, int len) {
  double sum = 0.0;
  for (int i = 0; i < len; i++) {
    output[i] = exp(x[i] - largest);
    sum += output[i];
  }
  return sum;
}

/**
 * Divide each value by their sum, so that they add up to 1; a step of activation_softmax(). It isn't
 * for callers, and it can change in each version.
 *
 * @param double *output
 *   The values.
 * @param int len
 *   How many there are.
 * @param double sum
 *   Their sum.
 */
static inline void activation_internal_divide_by_sum(double *output, int len, double sum) {
  for (int i = 0; i < len; i++) {
    output[i] /= sum;
  }
}

/**
 * Compute the softmax function for a vector of double values.
 *
 * A score may be -infinity: its probability is 0. The output may be the input itself.
 *
 * The function refuses a missing array, a length below 1, a score that is NaN or +infinity,
 * scores that are all -infinity, and two arrays that share only a part of their values. It
 * writes nothing then.
 *
 * @param const double *x
 *   The pointer to a vector with double values: the scores.
 * @param double *output
 *   The pointer to the vector where the output result will be stored.
 * @param int len
 *   The vector length.
 *
 * @return double*
 *   The output result vector; NULL when the call is refused.
 */
static inline double *activation_softmax(const double *x, double *output, int len) {
  if (x == NULL || output == NULL || len < 1) {
    return NULL;
  }
  if (activation_arrays_are_shifted(x, output, len)) {
    return NULL;
  }
  double largest = activation_largest_score(x, len);
  if (!isfinite(largest)) {
    return NULL;
  }
  double sum = activation_internal_write_exponentials(x, largest, output, len);
  activation_internal_divide_by_sum(output, len, sum);
  return output;
}

/**
 * Tell whether one array begins inside the other one, but not at the same place.
 *
 * A function that writes its results into an array of the caller refuses such a pair, as
 * activation_softmaxf() does. When the output begins inside the input, a result is written over a
 * value that is still needed. When the input begins inside the output, each value was read
 * before, and only the input of the caller is lost.
 *
 * It compares the addresses one after the other, because C puts two addresses in an order
 * only inside one array. So the time grows with the length.
 *
 * @param const float *x
 *   The values that are read. NULL isn't allowed.
 * @param const float *output
 *   The place for the results. NULL isn't allowed.
 * @param int len
 *   How many there are of each.
 *
 * @return int
 *   1 when it does; otherwise 0, also for one array in the place of both, and for two that
 *   stand side by side.
 */
static inline int activation_arrays_are_shiftedf(const float *x, const float *output, int len) {
  for (int i = 1; i < len; i++) {
    if (&x[i] == output || &output[i] == x) {
      return 1;
    }
  }
  return 0;
}

/**
 * Give the largest of some values, or NaN when one of them is NaN.
 *
 * So one look at the result tells whether softmax has an answer for them, as in
 * activation_softmaxf(): it's finite when no value is NaN or +infinity, and at least one isn't
 * -infinity.
 *
 * @param const float *x
 *   The values. NULL isn't allowed.
 * @param int len
 *   How many there are. Less than 1 isn't allowed.
 *
 * @return float
 *   The largest one, or NaN.
 */
static inline float activation_largest_scoref(const float *x, int len) {
  float largest = x[0];
  for (int i = 1; i < len; i++) {
    // No score is above NaN, so NaN stays once it is there.
    if (x[i] > largest || isnan(x[i])) {
      largest = x[i];
    }
  }
  return largest;
}

/**
 * Write the exponential of each score, less the largest one; a step of activation_softmaxf(). It isn't
 * for callers, and it can change in each version.
 *
 * Without that difference, expf() overflows for a large score. With it, no exponential is
 * above 1, and the probabilities stay the same: Deep Learning, equation 6.33.
 *
 * @param const float *x
 *   The scores.
 * @param float largest
 *   The largest one of them.
 * @param float *output
 *   The place for the exponentials.
 * @param int len
 *   How many there are.
 *
 * @return double
 *   The sum of the exponentials. A float would lose too much of it for a million scores.
 */
static inline double activation_internal_write_exponentialsf(const float *x, float largest, float *output, int len) {
  double sum = 0.0;
  for (int i = 0; i < len; i++) {
    output[i] = expf(x[i] - largest);
    sum += (double)output[i];
  }
  return sum;
}

/**
 * Divide each value by their sum, so that they add up to 1; a step of activation_softmaxf(). It isn't
 * for callers, and it can change in each version.
 *
 * @param float *output
 *   The values.
 * @param int len
 *   How many there are.
 * @param double sum
 *   Their sum.
 */
static inline void activation_internal_divide_by_sumf(float *output, int len, double sum) {
  for (int i = 0; i < len; i++) {
    double share = (double)output[i] / sum;
    output[i] = (float)share;
  }
}

/**
 * Compute the softmax function for a vector of float values.
 *
 * A score may be -infinity: its probability is 0. The output may be the input itself.
 *
 * The function refuses a missing array, a length below 1, a score that is NaN or +infinity,
 * scores that are all -infinity, and two arrays that share only a part of their values. It
 * writes nothing then.
 *
 * @param const float *x
 *   The pointer to a vector with float values: the scores.
 * @param float *output
 *   The pointer to the vector where the output result will be stored.
 * @param int len
 *   The vector length.
 *
 * @return float*
 *   The output result vector; NULL when the call is refused.
 */
static inline float *activation_softmaxf(const float *x, float *output, int len) {
  if (x == NULL || output == NULL || len < 1) {
    return NULL;
  }
  if (activation_arrays_are_shiftedf(x, output, len)) {
    return NULL;
  }
  float largest = activation_largest_scoref(x, len);
  if (!isfinite(largest)) {
    return NULL;
  }
  double sum = activation_internal_write_exponentialsf(x, largest, output, len);
  activation_internal_divide_by_sumf(output, len, sum);
  return output;
}

/**
 * Tell whether one array begins inside the other one, but not at the same place.
 *
 * A function that writes its results into an array of the caller refuses such a pair, as
 * activation_softmaxl() does. When the output begins inside the input, a result is written over a
 * value that is still needed. When the input begins inside the output, each value was read
 * before, and only the input of the caller is lost.
 *
 * It compares the addresses one after the other, because C puts two addresses in an order
 * only inside one array. So the time grows with the length.
 *
 * @param const long double *x
 *   The values that are read. NULL isn't allowed.
 * @param const long double *output
 *   The place for the results. NULL isn't allowed.
 * @param int len
 *   How many there are of each.
 *
 * @return int
 *   1 when it does; otherwise 0, also for one array in the place of both, and for two that
 *   stand side by side.
 */
static inline int activation_arrays_are_shiftedl(const long double *x, const long double *output, int len) {
  for (int i = 1; i < len; i++) {
    if (&x[i] == output || &output[i] == x) {
      return 1;
    }
  }
  return 0;
}

/**
 * Give the largest of some values, or NaN when one of them is NaN.
 *
 * So one look at the result tells whether softmax has an answer for them, as in
 * activation_softmaxl(): it's finite when no value is NaN or +infinity, and at least one isn't
 * -infinity.
 *
 * @param const long double *x
 *   The values. NULL isn't allowed.
 * @param int len
 *   How many there are. Less than 1 isn't allowed.
 *
 * @return long double
 *   The largest one, or NaN.
 */
static inline long double activation_largest_scorel(const long double *x, int len) {
  long double largest = x[0];
  for (int i = 1; i < len; i++) {
    // No score is above NaN, so NaN stays once it is there.
    if (x[i] > largest || isnan(x[i])) {
      largest = x[i];
    }
  }
  return largest;
}

/**
 * Write the exponential of each score, less the largest one; a step of activation_softmaxl(). It isn't
 * for callers, and it can change in each version.
 *
 * Without that difference, expl() overflows for a large score. With it, no exponential is
 * above 1, and the probabilities stay the same: Deep Learning, equation 6.33.
 *
 * @param const long double *x
 *   The scores.
 * @param long double largest
 *   The largest one of them.
 * @param long double *output
 *   The place for the exponentials.
 * @param int len
 *   How many there are.
 *
 * @return long double
 *   The sum of the exponentials.
 */
static inline long double activation_internal_write_exponentialsl(const long double *x, long double largest, long double *output, int len) {
  long double sum = 0.0L;
  for (int i = 0; i < len; i++) {
    output[i] = expl(x[i] - largest);
    sum += output[i];
  }
  return sum;
}

/**
 * Divide each value by their sum, so that they add up to 1; a step of activation_softmaxl(). It isn't
 * for callers, and it can change in each version.
 *
 * @param long double *output
 *   The values.
 * @param int len
 *   How many there are.
 * @param long double sum
 *   Their sum.
 */
static inline void activation_internal_divide_by_suml(long double *output, int len, long double sum) {
  for (int i = 0; i < len; i++) {
    output[i] /= sum;
  }
}

/**
 * Compute the softmax function for a vector of long double values.
 *
 * A score may be -infinity: its probability is 0. The output may be the input itself.
 *
 * The function refuses a missing array, a length below 1, a score that is NaN or +infinity,
 * scores that are all -infinity, and two arrays that share only a part of their values. It
 * writes nothing then.
 *
 * @param const long double *x
 *   The pointer to a vector with long double values: the scores.
 * @param long double *output
 *   The pointer to the vector where the output result will be stored.
 * @param int len
 *   The vector length.
 *
 * @return long double*
 *   The output result vector; NULL when the call is refused.
 */
static inline long double *activation_softmaxl(const long double *x, long double *output, int len) {
  if (x == NULL || output == NULL || len < 1) {
    return NULL;
  }
  if (activation_arrays_are_shiftedl(x, output, len)) {
    return NULL;
  }
  long double largest = activation_largest_scorel(x, len);
  // Only a finite number less itself is 0. isfinite() would take an infinity for a finite
  // number under Valgrind, which has no long double of its own.
  int is_finite = largest - largest == 0;
  if (is_finite == 0) {
    return NULL;
  }
  long double sum = activation_internal_write_exponentialsl(x, largest, output, len);
  activation_internal_divide_by_suml(output, len, sum);
  return output;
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
 * Compute the ReLU(x) function value for a given double.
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
 * Compute the ReLU(x) function value for a given float.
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
 * Compute the ReLU(x) function value for a given long double.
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
 * Calculate the identityf(x) value for a float.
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
 * Calculate the identityl(x) value for a long double.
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
 * of x / sqrt(2) is all that costs digits.
 *
 * This is the exact form. The approximations of the same paper, with tanh and with the
 * sigmoid, give slightly other numbers.
 *
 * @see https://arxiv.org/abs/1606.08415
 *   Hendrycks and Gimpel (2016), section 2: GELU(x) = x * Phi(x).
 */

/**
 * Calculate the density of the standard normal distribution, exp(-x^2 / 2) / sqrt(2 * pi);
 * a part of the derivative of GELU. It isn't for callers, and it can change in each version.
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
 * Multiply a number by a weight, where a weight of 0 leaves the number out.
 *
 * The usual product gives NaN for infinity times 0. Here, a weight of 0 gives 0 for every
 * number, as the end of GELU needs it, and a sum such as that of p * log(p). That holds for
 * NaN too: a caller that has to notice one looks at the number itself.
 *
 * Only the second argument is the weight: activation_weigh(INFINITY, 0) is 0, and
 * activation_weigh(0, INFINITY) is NaN.
 *
 * @param double x
 *   The number, which may be infinite.
 * @param double factor
 *   The weight, such as a probability or a density.
 *
 * @return double
 *   0 when the weight is 0, otherwise the product.
 */
static inline double activation_weigh(double x, double factor) {
  return (factor == 0) ? 0 : x * factor;
}

/**
 * Calculate the GELU(x) value for a double, and its derivative there.
 *
 * Both need the same erfc(), which takes most of the time, and this function calls it once.
 * The results are those of activation_gelu() and activation_gelu_derivative().
 *
 * @param double x
 *   The double value.
 * @param double *derivative
 *   The place for the derivative. NULL leaves it out.
 *
 * @return double
 *   The GELU value.
 */
static inline double activation_gelu_with_derivative(double x, double *derivative) {
  double root_two = sqrt(2.0);
  double scaled_x = -x / root_two;
  // erfc(-x / sqrt(2)) is twice the normal distribution's probability below x.
  double doubled_cdf = erfc(scaled_x);
  if (derivative != NULL) {
    double normal_cdf = 0.5 * doubled_cdf;
    double normal_density = activation_internal_normal_density(x);
    *derivative = normal_cdf + activation_weigh(x, normal_density);
  }
  double half_x = 0.5 * x;
  return activation_weigh(half_x, doubled_cdf);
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
  double derivative = 0.0;
  (void)activation_gelu_with_derivative(x, &derivative); // Only the derivative is asked for.
  return derivative;
}

/**
 * Calculate the density of the standard normal distribution, exp(-x^2 / 2) / sqrt(2 * pi);
 * a part of the derivative of GELU. It isn't for callers, and it can change in each version.
 *
 * @param float x
 *   The float value.
 *
 * @return float
 *   The density.
 */
static inline float activation_internal_normal_densityf(float x) {
  // ISO C's math.h has no pi, so sqrt(2 * pi) stands here, correctly rounded to a float.
  float sqrt_two_pi = 2.50662827f;
  float squared_x = x * x;
  float exponent = -0.5f * squared_x;
  return expf(exponent) / sqrt_two_pi;
}

/**
 * Multiply a number by a weight, where a weight of 0 leaves the number out.
 *
 * The usual product gives NaN for infinity times 0. Here, a weight of 0 gives 0 for every
 * number, as the end of GELU needs it, and a sum such as that of p * log(p). That holds for
 * NaN too: a caller that has to notice one looks at the number itself.
 *
 * Only the second argument is the weight: activation_weighf(INFINITY, 0) is 0, and
 * activation_weighf(0, INFINITY) is NaN.
 *
 * @param float x
 *   The number, which may be infinite.
 * @param float factor
 *   The weight, such as a probability or a density.
 *
 * @return float
 *   0 when the weight is 0, otherwise the product.
 */
static inline float activation_weighf(float x, float factor) {
  return (factor == 0) ? 0 : x * factor;
}

/**
 * Calculate the GELU(x) value for a float, and its derivative there.
 *
 * Both need the same erfc(), which takes most of the time, and this function calls it once.
 * The results are those of activation_geluf() and activation_gelu_derivativef().
 *
 * @param float x
 *   The float value.
 * @param float *derivative
 *   The place for the derivative. NULL leaves it out.
 *
 * @return float
 *   The GELU value.
 */
static inline float activation_gelu_with_derivativef(float x, float *derivative) {
  float root_two = sqrtf(2.0f);
  float scaled_x = -x / root_two;
  // erfc(-x / sqrt(2)) is twice the normal distribution's probability below x.
  float doubled_cdf = erfcf(scaled_x);
  if (derivative != NULL) {
    float normal_cdf = 0.5f * doubled_cdf;
    float normal_density = activation_internal_normal_densityf(x);
    *derivative = normal_cdf + activation_weighf(x, normal_density);
  }
  float half_x = 0.5f * x;
  return activation_weighf(half_x, doubled_cdf);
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
  float derivative = 0.0f;
  (void)activation_gelu_with_derivativef(x, &derivative); // Only the derivative is asked for.
  return derivative;
}

/**
 * Calculate the density of the standard normal distribution, exp(-x^2 / 2) / sqrt(2 * pi);
 * a part of the derivative of GELU. It isn't for callers, and it can change in each version.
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
 * Multiply a number by a weight, where a weight of 0 leaves the number out.
 *
 * The usual product gives NaN for infinity times 0. Here, a weight of 0 gives 0 for every
 * number, as the end of GELU needs it, and a sum such as that of p * log(p). That holds for
 * NaN too: a caller that has to notice one looks at the number itself.
 *
 * Only the second argument is the weight: activation_weighl(INFINITY, 0) is 0, and
 * activation_weighl(0, INFINITY) is NaN.
 *
 * @param long double x
 *   The number, which may be infinite.
 * @param long double factor
 *   The weight, such as a probability or a density.
 *
 * @return long double
 *   0 when the weight is 0, otherwise the product.
 */
static inline long double activation_weighl(long double x, long double factor) {
  return (factor == 0) ? 0 : x * factor;
}

/**
 * Calculate the GELU(x) value for a long double, and its derivative there.
 *
 * Both need the same erfc(), which takes most of the time, and this function calls it once.
 * The results are those of activation_gelul() and activation_gelu_derivativel().
 *
 * @param long double x
 *   The long double value.
 * @param long double *derivative
 *   The place for the derivative. NULL leaves it out.
 *
 * @return long double
 *   The GELU value.
 */
static inline long double activation_gelu_with_derivativel(long double x, long double *derivative) {
  long double root_two = sqrtl(2.0L);
  long double scaled_x = -x / root_two;
  // erfc(-x / sqrt(2)) is twice the normal distribution's probability below x.
  long double doubled_cdf = erfcl(scaled_x);
  if (derivative != NULL) {
    long double normal_cdf = 0.5L * doubled_cdf;
    long double normal_density = activation_internal_normal_densityl(x);
    *derivative = normal_cdf + activation_weighl(x, normal_density);
  }
  long double half_x = 0.5L * x;
  return activation_weighl(half_x, doubled_cdf);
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

#endif // ACTIVATION_H
