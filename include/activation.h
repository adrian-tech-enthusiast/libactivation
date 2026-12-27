/**
 * @file activation.h
 * @brief The activation functions of neural networks.
 *
 * Each function comes for double, for float with the suffix f, and for long double with the
 * suffix l. All of them are static inline: they are small and called often, so the compiler
 * can place their code where they are called.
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
#include <limits.h>
#include <math.h>
#include <stddef.h>

/**
 * What libactivation assumes about the machine. A compiler that has it otherwise
 * stops here with the message.
 */
_Static_assert(CHAR_BIT == 8, "libactivation needs bytes of 8 bits: the sizes of its numbers are counted in them");
_Static_assert(INT_MAX == 2147483647, "libactivation needs an int of 32 bits: the length of a vector is one");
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
 *    sigmoid'(x) = sigmoid(x) * (1 - sigmoid(x))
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
static inline double isigmoid(double x) {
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
static inline double isigmoid_derivative(double x) {
  double sigmoid = isigmoid(x);
  return sigmoid * (1 - sigmoid);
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
static inline float isigmoidf(float x) {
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
static inline float isigmoidf_derivative(float x) {
  float sigmoidf = isigmoidf(x);
  return sigmoidf * (1 - sigmoidf);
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
static inline long double isigmoidl(long double x) {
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
static inline long double isigmoidl_derivative(long double x) {
  long double sigmoidl = isigmoidl(x);
  return sigmoidl * (1 - sigmoidl);
}

/**
 * Hyperbolic Tangent Function.
 *
 * tanh(x) is a nonlinear activation function, with its center at 0 and
 * its value ranging between -1 and 1.
 *
 * tanh(x) can be expressed in numerous ways depending on the need, it can be
 * defined using the exponential function in several slightly different but
 * equivalent forms. Here are three common representations:
 *
 * 1. Basic Exponential Definition:
 *    tanh(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x))
 *
 * 2. Symmetric Form Definition:
 *    tanh(x) = (1 - exp(-2*x)) / (1 + exp(-2*x))
 *
 * 3. Alternate Symmetric Form:
 *    tanh(x) = (exp(2*x) - 1) / (exp(2*x) + 1)
 *
 * The form #2 is the stable one for non-negative x, because exp(-2*x) stays
 * within (0, 1] and never overflows. The form #3 is the stable one for
 * negative x, because exp(2*x) stays within (0, 1) and never overflows. The
 * functions below pick the form by the sign of x for this reason: the form
 * #3 alone overflows its exponential and returns NaN for large positive x,
 * above about 355 for a double and above about 44 for a float.
 *
 * These three forms showcase the flexibility in representing the hyperbolic
 * tangent function using exponential functions, each of these expressions
 * provides the same hyperbolic tangent function, each being particularly
 * useful under different computational circumstances.
 *
 * The derivative of the hyperbolic tangent (tanh) function can be expressed in
 * multiple equivalent forms, each tailored to different contexts or
 * computational requirements. Below is the standard and most commonly used
 * expression for the derivative of tanh(x):
 *
 * 1. Standard Derivative Definition:
 *    tanh'(x) = 1 - tanh(x)^2
 *
 * @see https://www.deeplearningbook.org/contents/mlp.html
 *   Deep Learning, section 6.3.2: tanh as an activation function, equation 6.39.
 * @see https://dlmf.nist.gov/4.28
 *   NIST Digital Library of Mathematical Functions, section 4.28: form #1, by the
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
static inline double itanh(double x) {
  if (x >= 0) {
    double exponential = exp(-2 * x);
    double numerator = 1 - exponential;
    double denominator = 1 + exponential;
    return numerator / denominator;
  }
  double exponential = exp(2 * x);
  double numerator = exponential - 1;
  double denominator = exponential + 1;
  return numerator / denominator;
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
static inline double itanh_derivative(double x) {
  double tanh_value = itanh(x);
  return 1 - tanh_value * tanh_value;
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
static inline float itanhf(float x) {
  if (x >= 0) {
    float exponential = expf(-2 * x);
    float numerator = 1 - exponential;
    float denominator = 1 + exponential;
    return numerator / denominator;
  }
  float exponential = expf(2 * x);
  float numerator = exponential - 1;
  float denominator = exponential + 1;
  return numerator / denominator;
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
static inline float itanhf_derivative(float x) {
  float tanh_value = itanhf(x);
  return 1 - tanh_value * tanh_value;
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
static inline long double itanhl(long double x) {
  if (x >= 0) {
    long double exponential = expl(-2 * x);
    long double numerator = 1 - exponential;
    long double denominator = 1 + exponential;
    return numerator / denominator;
  }
  long double exponential = expl(2 * x);
  long double numerator = exponential - 1;
  long double denominator = exponential + 1;
  return numerator / denominator;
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
static inline long double itanhl_derivative(long double x) {
  long double tanh_value = itanhl(x);
  return 1 - tanh_value * tanh_value;
}

/**
 * Softmax Function.
 *
 * The softmax function is a mathematical function that converts a vector of
 * numerical values into a probability distribution. Each output value of the
 * softmax function represents the probability that the corresponding input is
 * the "most probable" given the entire set of inputs.
 *
 * The function exponentiates each input value, making larger inputs
 * disproportionately larger, and then normalizes these values by dividing by
 * the sum of all exponentiated values. This process ensures that the output
 * values are in the range (0, 1) and sum up to 1, making them directly
 * interpretable as probabilities.
 *
 * Softmax is commonly used in classification tasks in machine learning,
 * particularly when the model needs to determine the likelihood of multiple
 * categories.
 *
 * @see https://www.deeplearningbook.org/contents/mlp.html
 *   Deep Learning, section 6.2.2.3: equation 6.29, computed as equation 6.33.
 */

/**
 * Give the largest of some scores; a step of isoftmax().
 *
 * @param const double *x
 *   The scores.
 * @param int len
 *   How many there are, at least 1.
 *
 * @return double
 *   The largest one.
 */
static inline double activation_largest_score(const double *x, int len) {
  double largest = x[0];
  for (int i = 1; i < len; i++) {
    if (x[i] > largest) {
      largest = x[i];
    }
  }
  return largest;
}

/**
 * Write the exponential of each score, less the largest one; a step of isoftmax().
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
static inline double activation_write_exponentials(const double *x, double largest, double *output, int len) {
  double sum = 0.0;
  for (int i = 0; i < len; i++) {
    output[i] = exp(x[i] - largest);
    sum += output[i];
  }
  return sum;
}

/**
 * Divide each value by their sum, so that they add up to 1; a step of isoftmax().
 *
 * @param double *output
 *   The values.
 * @param int len
 *   How many there are.
 * @param double sum
 *   Their sum.
 */
static inline void activation_divide_by_sum(double *output, int len, double sum) {
  for (int i = 0; i < len; i++) {
    output[i] /= sum;
  }
}

/**
 * Compute the softmax function for a vector of double values.
 *
 * The function reads the input vector but never writes it, so a read-only
 * input can be passed. It refuses a NULL input, a NULL output or a length
 * below 1, and writes nothing when it refuses.
 *
 * @param const double *x
 *   The pointer to a vector with double values.
 * @param double *output
 *   The pointer to the vector where the output result will be stored.
 * @param int len
 *   The vector length.
 *
 * @return double*
 *   The output result vector; otherwise NULL.
 */
static inline double *isoftmax(const double *x, double *output, int len) {
  if (x == NULL || output == NULL || len < 1) {
    return NULL;
  }
  double largest = activation_largest_score(x, len);
  double sum = activation_write_exponentials(x, largest, output, len);
  activation_divide_by_sum(output, len, sum);
  return output;
}

/**
 * Give the largest of some scores; a step of isoftmaxf().
 *
 * @param const float *x
 *   The scores.
 * @param int len
 *   How many there are, at least 1.
 *
 * @return float
 *   The largest one.
 */
static inline float activation_largest_scoref(const float *x, int len) {
  float largest = x[0];
  for (int i = 1; i < len; i++) {
    if (x[i] > largest) {
      largest = x[i];
    }
  }
  return largest;
}

/**
 * Write the exponential of each score, less the largest one; a step of isoftmaxf().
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
 * @return float
 *   The sum of the exponentials.
 */
static inline float activation_write_exponentialsf(const float *x, float largest, float *output, int len) {
  float sum = 0.0f;
  for (int i = 0; i < len; i++) {
    output[i] = expf(x[i] - largest);
    sum += output[i];
  }
  return sum;
}

/**
 * Divide each value by their sum, so that they add up to 1; a step of isoftmaxf().
 *
 * @param float *output
 *   The values.
 * @param int len
 *   How many there are.
 * @param float sum
 *   Their sum.
 */
static inline void activation_divide_by_sumf(float *output, int len, float sum) {
  for (int i = 0; i < len; i++) {
    output[i] /= sum;
  }
}

/**
 * Compute the softmax function for a vector of float values.
 *
 * The function reads the input vector but never writes it, so a read-only
 * input can be passed. It refuses a NULL input, a NULL output or a length
 * below 1, and writes nothing when it refuses.
 *
 * @param const float *x
 *   The pointer to a vector with float values.
 * @param float *output
 *   The pointer to the vector where the output result will be stored.
 * @param int len
 *   The vector length.
 *
 * @return float*
 *   The output result vector; otherwise NULL.
 */
static inline float *isoftmaxf(const float *x, float *output, int len) {
  if (x == NULL || output == NULL || len < 1) {
    return NULL;
  }
  float largest = activation_largest_scoref(x, len);
  float sum = activation_write_exponentialsf(x, largest, output, len);
  activation_divide_by_sumf(output, len, sum);
  return output;
}

/**
 * Give the largest of some scores; a step of isoftmaxl().
 *
 * @param const long double *x
 *   The scores.
 * @param int len
 *   How many there are, at least 1.
 *
 * @return long double
 *   The largest one.
 */
static inline long double activation_largest_scorel(const long double *x, int len) {
  long double largest = x[0];
  for (int i = 1; i < len; i++) {
    if (x[i] > largest) {
      largest = x[i];
    }
  }
  return largest;
}

/**
 * Write the exponential of each score, less the largest one; a step of isoftmaxl().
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
static inline long double activation_write_exponentialsl(const long double *x, long double largest, long double *output, int len) {
  long double sum = 0.0L;
  for (int i = 0; i < len; i++) {
    output[i] = expl(x[i] - largest);
    sum += output[i];
  }
  return sum;
}

/**
 * Divide each value by their sum, so that they add up to 1; a step of isoftmaxl().
 *
 * @param long double *output
 *   The values.
 * @param int len
 *   How many there are.
 * @param long double sum
 *   Their sum.
 */
static inline void activation_divide_by_suml(long double *output, int len, long double sum) {
  for (int i = 0; i < len; i++) {
    output[i] /= sum;
  }
}

/**
 * Compute the softmax function for a vector of long double values.
 *
 * The function reads the input vector but never writes it, so a read-only
 * input can be passed. It refuses a NULL input, a NULL output or a length
 * below 1, and writes nothing when it refuses.
 *
 * @param const long double *x
 *   The pointer to a vector with long double values.
 * @param long double *output
 *   The pointer to the vector where the output result will be stored.
 * @param int len
 *   The vector length.
 *
 * @return long double*
 *   The output result vector; otherwise NULL.
 */
static inline long double *isoftmaxl(const long double *x, long double *output, int len) {
  if (x == NULL || output == NULL || len < 1) {
    return NULL;
  }
  long double largest = activation_largest_scorel(x, len);
  long double sum = activation_write_exponentialsl(x, largest, output, len);
  activation_divide_by_suml(output, len, sum);
  return output;
}

/**
 * Rectified Linear Unit (ReLU) function.
 *
 * This function simply sets all negative values to zero and outputs the input
 * directly for all non-negative values.
 *
 * 1. Definition:
 *    ReLU(x) = max(0, x)
 *
 * The formula indicates that if the input x is less than zero, the output will
 * be zero, and if x is greater than or equal to zero, the output will be x
 * itself.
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
static inline double irelu(double x) {
  return (x > 0) ? x : 0;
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
static inline float ireluf(float x) {
  return (x > 0) ? x : 0;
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
static inline long double irelul(long double x) {
  return (x > 0) ? x : 0;
}

/**
 * The identity function.
 *
 * A math function where the input is returned as the same output is called the
 * identity function. The identity function is typically denoted as f(x)=x.
 * For any input x, the output is exactly x. This function essentially maps
 * every element in its domain to itself.
 *
 * 1. Definition:
 *    identity(x) = x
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
static inline double identity(double x) {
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
static inline float identityf(float x) {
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
static inline long double identityl(long double x) {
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
 * the left tail erf rounds to -1 and the sum cancels to 0, losing every digit
 * (below about x = -8 in double, where GELU is still nonzero but tiny), while
 * erfc has no cancellation and keeps every digit in both tails. Neither form
 * overflows: erfc stays within [0, 2] for every input, and exp(-x^2 / 2)
 * underflows harmlessly to 0 for a large |x|, so no sign-based form selection
 * is needed.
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
static inline double activation_normal_density(double x) {
  // ISO C's math.h has no pi, so sqrt(2 * pi) stands here, correctly rounded to a double.
  double sqrt_two_pi = 2.5066282746310005;
  double squared_x = x * x;
  double exponent = -0.5 * squared_x;
  return exp(exponent) / sqrt_two_pi;
}

/**
 * Calculate the GELU(x) value for a double, and its derivative there.
 *
 * Both need the same erfc(), which takes most of the time, and this function calls it once.
 * The results are those of igelu() and igelu_derivative().
 *
 * @param double x
 *   The double value.
 * @param double *derivative
 *   The place for the derivative. NULL leaves it out.
 *
 * @return double
 *   The GELU value.
 */
static inline double igelu_with_derivative(double x, double *derivative) {
  double root_two = sqrt(2.0);
  double scaled_x = -x / root_two;
  // erfc(-x / sqrt(2)) is twice the normal distribution's probability below x.
  double doubled_cdf = erfc(scaled_x);
  if (derivative != NULL) {
    double normal_cdf = 0.5 * doubled_cdf;
    double x_times_density = x * activation_normal_density(x);
    *derivative = normal_cdf + x_times_density;
  }
  double half_x = 0.5 * x;
  return half_x * doubled_cdf;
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
static inline double igelu(double x) {
  return igelu_with_derivative(x, NULL);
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
static inline double igelu_derivative(double x) {
  double derivative = 0.0;
  (void)igelu_with_derivative(x, &derivative); // Only the derivative is asked for.
  return derivative;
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
static inline float activation_normal_densityf(float x) {
  // ISO C's math.h has no pi, so sqrt(2 * pi) stands here, correctly rounded to a float.
  float sqrt_two_pi = 2.50662827f;
  float squared_x = x * x;
  float exponent = -0.5f * squared_x;
  return expf(exponent) / sqrt_two_pi;
}

/**
 * Calculate the GELU(x) value for a float, and its derivative there.
 *
 * Both need the same erfc(), which takes most of the time, and this function calls it once.
 * The results are those of igeluf() and igeluf_derivative().
 *
 * @param float x
 *   The float value.
 * @param float *derivative
 *   The place for the derivative. NULL leaves it out.
 *
 * @return float
 *   The GELU value.
 */
static inline float igeluf_with_derivative(float x, float *derivative) {
  float root_two = sqrtf(2.0f);
  float scaled_x = -x / root_two;
  // erfc(-x / sqrt(2)) is twice the normal distribution's probability below x.
  float doubled_cdf = erfcf(scaled_x);
  if (derivative != NULL) {
    float normal_cdf = 0.5f * doubled_cdf;
    float x_times_density = x * activation_normal_densityf(x);
    *derivative = normal_cdf + x_times_density;
  }
  float half_x = 0.5f * x;
  return half_x * doubled_cdf;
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
static inline float igeluf(float x) {
  return igeluf_with_derivative(x, NULL);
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
static inline float igeluf_derivative(float x) {
  float derivative = 0.0f;
  (void)igeluf_with_derivative(x, &derivative); // Only the derivative is asked for.
  return derivative;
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
static inline long double activation_normal_densityl(long double x) {
  // ISO C's math.h has no pi, so sqrt(2 * pi) stands here, correctly rounded to a long double.
  long double sqrt_two_pi = 2.5066282746310005024157653L;
  long double squared_x = x * x;
  long double exponent = -0.5L * squared_x;
  return expl(exponent) / sqrt_two_pi;
}

/**
 * Calculate the GELU(x) value for a long double, and its derivative there.
 *
 * Both need the same erfc(), which takes most of the time, and this function calls it once.
 * The results are those of igelul() and igelul_derivative().
 *
 * @param long double x
 *   The long double value.
 * @param long double *derivative
 *   The place for the derivative. NULL leaves it out.
 *
 * @return long double
 *   The GELU value.
 */
static inline long double igelul_with_derivative(long double x, long double *derivative) {
  long double root_two = sqrtl(2.0L);
  long double scaled_x = -x / root_two;
  // erfc(-x / sqrt(2)) is twice the normal distribution's probability below x.
  long double doubled_cdf = erfcl(scaled_x);
  if (derivative != NULL) {
    long double normal_cdf = 0.5L * doubled_cdf;
    long double x_times_density = x * activation_normal_densityl(x);
    *derivative = normal_cdf + x_times_density;
  }
  long double half_x = 0.5L * x;
  return half_x * doubled_cdf;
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
static inline long double igelul(long double x) {
  return igelul_with_derivative(x, NULL);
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
static inline long double igelul_derivative(long double x) {
  long double derivative = 0.0L;
  (void)igelul_with_derivative(x, &derivative); // Only the derivative is asked for.
  return derivative;
}

#endif // ACTIVATION_H
