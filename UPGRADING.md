# Upgrading libactivation

What a program has to change for each new major version of libactivation, with the newest first.

## From version 3 to version 4

**Look at each call of `activation_softmax()` first.** It gave a pointer, and NULL when it refused.
Now it gives an `enum activation_status`, and `ACTIVATION_OK` is 0. So
`if (activation_softmax(...))` still compiles, and means the opposite. The compiler warns about a
comparison with NULL. The same holds for `activation_softmaxf()` and `activation_softmaxl()`.

| Version 3 | Version 4 |
|---|---|
| `activation_softmax(scores, output, count) != NULL` | `activation_softmax(scores, probabilities, count) == ACTIVATION_OK` |
| an `int` as the count | a `size_t` |
| `activation_sigmoidf()`, `activation_sigmoidl()` and each other function for `float` or `long double` | the same, with `#include <activation_float.h>` or `#include <activation_long_double.h>` |

When the scores have no answer, softmax writes NaN into every probability. Version 3 left what was
there before. A call with a wrong argument still writes nothing.

The library is four headers now. Install all of them, and version 2 of
[libnum](https://github.com/adrian-tech-enthusiast/libnum) first. Every result that is a number has the
same bits as before.

## From version 2 to version 3

Three helpers are functions of [libnum](https://github.com/adrian-tech-enthusiast/libnum) now, which
`activation.h` includes. So a program that calls one of them only changes its name:

| Version 2 | Version 3 |
|---|---|
| `activation_weigh()` | `num_weigh()` |
| `activation_largest_score()` | `num_largest()`, with a `size_t` as the count |
| `activation_arrays_are_shifted()` | `num_are_shifted()`, with a `size_t` as the count |

The same holds for the functions with the suffixes `f` and `l`. The compiler reports each old name.

`activation_sigmoid()` is calculated in another way below 0, so nearly half of its results for a
negative x can differ in the last digit. Numbers that a program has saved don't come out again bit
for bit there. And it no longer gives 0 as long as the right number fits into its type:

| Call | Version 2 | Version 3 |
|---|---|---|
| `activation_sigmoid(-720)` | 0, and the flag of an overflow | 2.03e-313 |
| `activation_sigmoidf(-100)` | 0, and the flag of an overflow | 3.72e-44 |

## From version 1 to version 2

Every function begins with the name of the library now, and the suffix of the precision stands at
the end of the name:

| Version 1 | Version 2 |
|---|---|
| `isigmoid()`, `isigmoid_derivative()` | `activation_sigmoid()`, `activation_sigmoid_derivative()` |
| `itanh()`, `itanh_derivative()` | `activation_tanh()`, `activation_tanh_derivative()` |
| `irelu()` | `activation_relu()` |
| `identity()` | `activation_identity()` |
| `igelu()`, `igelu_derivative()`, `igelu_with_derivative()` | `activation_gelu()`, `activation_gelu_derivative()`, `activation_gelu_with_derivative()` |
| `isoftmax()` | `activation_softmax()` |
| `isigmoidf_derivative()`, with the suffix in the middle | `activation_sigmoid_derivativef()`, and so on for each `f` and `l` |

No argument changes, and the compiler reports each old name. These calls answer otherwise. The table
has their old names, which say what to look for in your program:

| Call | Version 1 | Version 2 |
|---|---|---|
| `isigmoid_derivative(40)`, `isigmoidf_derivative(17)`, `itanh_derivative(20)`, and larger inputs; for tanh also below -20 | 0: a network got no gradient there, and learned nothing from it | 4.25e-18, 4.14e-08 and 1.7e-17 |
| `isoftmax()` with a score of NaN or +infinity, or with nothing but -infinity | returned the output, with NaN in it | returns NULL, and writes nothing |
| `isoftmax()` when one array begins inside the other one | returned the output, with wrong probabilities | returns NULL, and writes nothing |
| `irelu(NAN)` | 0 | NaN, as the other functions give it |
| `igelu(-INFINITY)` | NaN | 0 |
| `igelu_derivative()` of -infinity and of +infinity | NaN | 0 and 1 |
| `igelu()` so far below 0 that the result is too small for a number, such as `igelu(-40)` | -0 | 0 |
| `itanh(-0.0)` | 0 | -0 |

So a program that calls `activation_softmax()` has to look for NULL now, also when its arrays and
its count are right. The same holds for the functions with the suffixes `f` and `l`.

These functions give other last digits, so numbers that a program has saved don't come out again bit
for bit:

| Function | What was wrong |
|---|---|
| `isigmoid_derivative()`, `itanh_derivative()` | more and more of the result, the further the input is from 0, and at last all of it |
| `itanh()` | the digits near 0: `itanhf(0.001f)` was 0.0010000026 |
| `isoftmaxf()` | the sum: a million probabilities could add up to 1.006 |
