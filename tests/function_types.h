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
