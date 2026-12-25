/**
 * @file activation.h
 * @brief The activation functions of neural networks.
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
 * Note: We define the function as 'static inline' to enhance performance
 * and reduce execution time. This choice is made because the function is
 * lightweight and frequently utilized, allowing it to be seamlessly integrated
 * into the code where it is invoked. Consequently, this approach minimizes the
 * overhead typically incurred by function calls.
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
 * Calculates the derivative of the sigmoid(x) function for the given double.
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
 * Calculates the derivative of the sigmoid(x) function for the given float.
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
 * Calculates the derivative of the sigmoid(x) func for the given long double.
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
 * Note: We define the function as 'static inline' to enhance performance
 * and reduce execution time. This choice is made because the function is
 * lightweight and frequently utilized, allowing it to be seamlessly integrated
 * into the code where it is invoked. Consequently, this approach minimizes the
 * overhead typically incurred by function calls.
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
  // Pick the form by the sign of x so the exponential never overflows: for
  // x >= 0, the symmetric form's exp(-2 * x) stays within (0, 1]; for x < 0,
  // the alternate symmetric form's exp(2 * x) stays within (0, 1).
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
 * Calculates the derivative of the tanh(x) function for the given double.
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
  // Pick the form by the sign of x so the exponential never overflows: for
  // x >= 0, the symmetric form's expf(-2 * x) stays within (0, 1]; for x < 0,
  // the alternate symmetric form's expf(2 * x) stays within (0, 1).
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
 * Calculates the derivative of the tanh(x) function for the given float.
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
  // Pick the form by the sign of x so the exponential never overflows: for
  // x >= 0, the symmetric form's expl(-2 * x) stays within (0, 1]; for x < 0,
  // the alternate symmetric form's expl(2 * x) stays within (0, 1).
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
 * Calculates the derivative of the tanh(x) func for the given long double.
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
 * Note: We define the function as 'static inline' to enhance performance
 * and reduce execution time. This choice is made because the function is
 * lightweight and frequently utilized, allowing it to be seamlessly integrated
 * into the code where it is invoked. Consequently, this approach minimizes the
 * overhead typically incurred by function calls.
 *
 * @see https://www.deeplearningbook.org/contents/mlp.html
 *   Deep Learning, section 6.2.2.3: equation 6.29, computed as equation 6.33.
 */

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
  // Refuse a NULL input, a NULL output or a length below 1: x[0] is
  // read below, and there would be no value to return.
  if (x == NULL || output == NULL || len < 1) {
    return NULL;
  }
  // Find the maximum value to avoid numerical issues during exponentiation.
  double max = x[0];
  for (int i = 1; i < len; i++) {
    if (x[i] > max) {
      max = x[i];
    }
  }
  // Subtract the max and exponentiate: Deep Learning, equation 6.33.
  double sum = 0.0;
  for (int j = 0; j < len; j++) {
    output[j] = exp(x[j] - max);
    sum += output[j];
  }
  // Normalize to get probabilities that sum to 1.
  for (int k = 0; k < len; k++) {
    output[k] /= sum;
  }
  return output;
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
  // Refuse a NULL input, a NULL output or a length below 1: x[0] is
  // read below, and there would be no value to return.
  if (x == NULL || output == NULL || len < 1) {
    return NULL;
  }
  // Find the maximum value to avoid numerical issues during exponentiation.
  float max = x[0];
  for (int i = 1; i < len; i++) {
    if (x[i] > max) {
      max = x[i];
    }
  }
  // Subtract the max and exponentiate: Deep Learning, equation 6.33.
  float sum = 0.0;
  for (int j = 0; j < len; j++) {
    output[j] = expf(x[j] - max);
    sum += output[j];
  }
  // Normalize to get probabilities that sum to 1.
  for (int k = 0; k < len; k++) {
    output[k] /= sum;
  }
  return output;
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
  // Refuse a NULL input, a NULL output or a length below 1: x[0] is
  // read below, and there would be no value to return.
  if (x == NULL || output == NULL || len < 1) {
    return NULL;
  }
  // Find the maximum value to avoid numerical issues during exponentiation.
  long double max = x[0];
  for (int i = 1; i < len; i++) {
    if (x[i] > max) {
      max = x[i];
    }
  }
  // Subtract the max and exponentiate: Deep Learning, equation 6.33.
  long double sum = 0.0;
  for (int j = 0; j < len; j++) {
    output[j] = expl(x[j] - max);
    sum += output[j];
  }
  // Normalize to get probabilities that sum to 1.
  for (int k = 0; k < len; k++) {
    output[k] /= sum;
  }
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
 * Note: We define the function as 'static inline' to enhance performance
 * and reduce execution time. This choice is made because the function is
 * lightweight and frequently utilized, allowing it to be seamlessly integrated
 * into the code where it is invoked. Consequently, this approach minimizes the
 * overhead typically incurred by function calls.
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
 *
 * 1. Definition:
 *    identity(x) = x
 *
 * Note: We define the function as 'static inline' to enhance performance
 * and reduce execution time. This choice is made because the function is
 * lightweight and frequently utilized, allowing it to be seamlessly integrated
 * into the code where it is invoked. Consequently, this approach minimizes the
 * overhead typically incurred by function calls.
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
 * Note: We define the function as 'static inline' to enhance performance
 * and reduce execution time. This choice is made because the function is
 * lightweight and frequently utilized, allowing it to be seamlessly integrated
 * into the code where it is invoked. Consequently, this approach minimizes the
 * overhead typically incurred by function calls.
 *
 * This is the exact form. The approximations of the same paper, with tanh and with the
 * sigmoid, give slightly other numbers.
 *
 * @see https://arxiv.org/abs/1606.08415
 *   Hendrycks and Gimpel (2016), section 2: GELU(x) = x * Phi(x).
 */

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
  // gelu(x) = x * Phi(x), with Phi(x) = 0.5 * erfc(-x / sqrt(2)); the erfc
  // form keeps every digit in the left tail, where 1 + erf cancels to 0.
  double root_two = sqrt(2.0);
  double scaled_x = -x / root_two;
  double complementary_error_function = erfc(scaled_x);
  double half_x = 0.5 * x;
  double value = half_x * complementary_error_function;
  if (derivative == NULL) {
    return value;
  }

  // Phi(x), the standard normal CDF. It isn't value / x, because that would
  // divide by zero at x = 0.
  double normal_cdf = 0.5 * complementary_error_function;
  // phi(x), the standard normal density: exp(-x^2 / 2) / sqrt(2 * pi).
  // ISO C's math.h has no pi, so sqrt(2 * pi) is fixed here, correctly rounded
  // to a double.
  const double sqrt_two_pi = 2.5066282746310005;
  double squared_x = x * x;
  double exponent = -0.5 * squared_x;
  double normal_density = exp(exponent) / sqrt_two_pi;
  // gelu'(x) = Phi(x) + x * phi(x).
  double x_times_density = x * normal_density;
  *derivative = normal_cdf + x_times_density;
  return value;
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
 * Calculates the derivative of the GELU(x) function for the given double.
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
  // gelu(x) = x * Phi(x), with Phi(x) = 0.5 * erfc(-x / sqrt(2)); the erfc
  // form keeps every digit in the left tail, where 1 + erf cancels to 0.
  float root_two = sqrtf(2.0f);
  float scaled_x = -x / root_two;
  float complementary_error_function = erfcf(scaled_x);
  float half_x = 0.5f * x;
  float value = half_x * complementary_error_function;
  if (derivative == NULL) {
    return value;
  }

  // Phi(x), the standard normal CDF. It isn't value / x, because that would
  // divide by zero at x = 0.
  float normal_cdf = 0.5f * complementary_error_function;
  // phi(x), the standard normal density: exp(-x^2 / 2) / sqrt(2 * pi).
  // ISO C's math.h has no pi, so sqrt(2 * pi) is fixed here, correctly rounded
  // to a float.
  const float sqrt_two_pi = 2.50662827f;
  float squared_x = x * x;
  float exponent = -0.5f * squared_x;
  float normal_density = expf(exponent) / sqrt_two_pi;
  // gelu'(x) = Phi(x) + x * phi(x).
  float x_times_density = x * normal_density;
  *derivative = normal_cdf + x_times_density;
  return value;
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
 * Calculates the derivative of the GELU(x) function for the given float.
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
  // gelu(x) = x * Phi(x), with Phi(x) = 0.5 * erfc(-x / sqrt(2)); the erfc
  // form keeps every digit in the left tail, where 1 + erf cancels to 0.
  long double root_two = sqrtl(2.0L);
  long double scaled_x = -x / root_two;
  long double complementary_error_function = erfcl(scaled_x);
  long double half_x = 0.5L * x;
  long double value = half_x * complementary_error_function;
  if (derivative == NULL) {
    return value;
  }

  // Phi(x), the standard normal CDF. It isn't value / x, because that would
  // divide by zero at x = 0.
  long double normal_cdf = 0.5L * complementary_error_function;
  // phi(x), the standard normal density: exp(-x^2 / 2) / sqrt(2 * pi).
  // ISO C's math.h has no pi, so sqrt(2 * pi) is fixed here, correctly rounded
  // to a long double.
  const long double sqrt_two_pi = 2.5066282746310005024157653L;
  long double squared_x = x * x;
  long double exponent = -0.5L * squared_x;
  long double normal_density = expl(exponent) / sqrt_two_pi;
  // gelu'(x) = Phi(x) + x * phi(x).
  long double x_times_density = x * normal_density;
  *derivative = normal_cdf + x_times_density;
  return value;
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
 * Calculates the derivative of the GELU(x) function for the given long double.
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
