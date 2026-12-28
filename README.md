# libactivation

| **Language** | **Coverage** |
|---|---|
| ![C11](.github/language.svg) | [![coverage](.github/coverage.svg)](https://github.com/adrian-tech-enthusiast/libactivation/actions/workflows/unit-tests.yml) |

A C library with the activation functions of neural networks: sigmoid, tanh, ReLU, GELU, softmax and
the identity. They follow the book [Deep Learning](https://www.deeplearningbook.org) and the
[paper on GELU](https://arxiv.org/abs/1606.08415). The library is one header, so the compiler can
place each function's code where it is called.

## Features

- **Three precisions:** each function comes for `double`, for `float` with the suffix `f`, and for
  `long double` with the suffix `l`: `activation_sigmoid()`, `activation_sigmoidf()` and
  `activation_sigmoidl()`.
- **Derivatives for training:** sigmoid, tanh and GELU have theirs, such as
  `activation_sigmoid_derivative()`. `activation_gelu_with_derivative()` gives the GELU and its
  derivative together, in about 40 % less time. ReLU and softmax need no function: the derivative of
  ReLU is 1 above 0 and 0 below it, and with the cross-entropy as the loss, the gradient of a score
  is its probability less its target.
- **Softmax for large scores:** it stays finite when a score is too large for `exp()`.
- **Nothing to link but the math library:** no library file, no global state, no allocation. Only
  the functions of the C library leave a trace: `exp()` and `erfc()` may set `errno` and the
  floating-point flags when a result is too small for its type.

## Standards and papers

| Source | What the library takes from it | Where |
|---|---|---|
| Ian Goodfellow, Yoshua Bengio and Aaron Courville, [Deep Learning](https://www.deeplearningbook.org) (MIT Press, 2016), section 3.10, equations 3.30 and 3.34 | sigmoid and its derivative | `activation_sigmoid()`, `activation_sigmoid_derivative()` |
| the same, [section 6.3.2](https://www.deeplearningbook.org/contents/mlp.html), equation 6.39 | tanh as an activation function | `activation_tanh()` |
| the same, section 6.2.2.3, equations 6.29 and 6.33 | softmax, in the form that stays finite | `activation_softmax()` |
| Vinod Nair and Geoffrey E. Hinton, [Rectified Linear Units Improve Restricted Boltzmann Machines](https://www.cs.toronto.edu/~fritz/absps/reluICML.pdf) (ICML, 2010), section 4 | ReLU, max(0, x) | `activation_relu()` |
| Dan Hendrycks and Kevin Gimpel, [Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415) (2016), section 2 | GELU, in its exact form | `activation_gelu()` |

What is different:

- **GELU:** the paper also has two faster forms, with `tanh()` and with the sigmoid. They give
  slightly other numbers, and this library has neither. The exact one is calculated with `erfc()`
  in place of `erf()`, which keeps the digits of large negative inputs.
- **ReLU:** the paper adds noise to its units in a part of the training. This one is the function
  without noise.
- **The derivatives of tanh and GELU** aren't in these sources. They come from the usual rules of
  calculus.

## Requirements

You need a C compiler, such as `gcc` or `clang`, and the math library that comes with it. This
library comes first, because `activation.h` includes its header:

| Library | Version | What it does here |
|---|---|---|
| [libnum](https://github.com/adrian-tech-enthusiast/libnum#installation) | [1.6.0](https://github.com/adrian-tech-enthusiast/libnum/releases/tag/v1.6.0) or later | finds the largest score, compares the places of two arrays, and multiplies by a density that may be 0, header only |

## Installation

The library is one header, `activation.h`: each function is `static inline`, so there is no library
file. The newest version is on the
[releases page](https://github.com/adrian-tech-enthusiast/libactivation/releases). These commands
install version 2.0.1:

```bash
VERSION=v2.0.1
sudo curl -fL https://raw.githubusercontent.com/adrian-tech-enthusiast/libactivation/$VERSION/include/activation.h -o /usr/local/include/activation.h
```

## Usage

### Example 1: one value

```c
#include <stdio.h>
#include <activation.h>

int main(void) {
  double input = -0.5;
  double sigmoid = activation_sigmoid(input);
  double hyperbolic_tangent = activation_tanh(input);
  double relu = activation_relu(input);
  double gelu = activation_gelu(input);
  printf("sigmoid: %f\n", sigmoid);
  printf("tanh:    %f\n", hyperbolic_tangent);
  printf("ReLU:    %f\n", relu);
  printf("GELU:    %f\n", gelu);
  return 0;
}
```

It prints:

```text
sigmoid: 0.377541
tanh:    -0.462117
ReLU:    0.000000
GELU:    -0.154269
```

### Example 2: softmax

Softmax turns scores into probabilities: none is negative, and they add up to 1. The output may be
the array of the scores. It returns NULL, and writes nothing, when there is no answer:

- an array is NULL, or the count is below 1;
- a score is NaN or +infinity, or every score is -infinity;
- the output begins inside the scores, or the scores inside the output.

```c
#include <stdio.h>
#include <activation.h>

int main(void) {
  const double scores[] = {1.0, 2.0, 3.0};
  double probabilities[3];
  if (activation_softmax(scores, probabilities, 3) == NULL) {
    return 1;
  }
  printf("%f %f %f\n", probabilities[0], probabilities[1], probabilities[2]);
  return 0;
}
```

It prints `0.090031 0.244728 0.665241`.

### Compiling

Save an example as `my_program.c`, and compile it:

```bash
gcc -o my_program my_program.c -lm
```

## API

Each function is described in [`include/activation.h`](include/activation.h). The ones for `double`:

| Function | What it does |
|---|---|
| `double activation_sigmoid(double x)`, `double activation_sigmoid_derivative(double x)` | sigmoid, 1 / (1 + e^-x) |
| `double activation_tanh(double x)`, `double activation_tanh_derivative(double x)` | the hyperbolic tangent |
| `double activation_gelu(double x)`, `double activation_gelu_derivative(double x)` | GELU, x times the normal distribution's probability below x |
| `double activation_gelu_with_derivative(double x, double *derivative)` | GELU, and its derivative in `*derivative`; NULL leaves the derivative out |
| `double activation_relu(double x)` | ReLU: x when it is positive, otherwise 0 |
| `double activation_identity(double x)` | x itself |
| `double* activation_softmax(const double *scores, double *output, int count)` | softmax of `count` scores into `output` |

The functions whose names begin with `activation_internal_` can change in each version.

## How it is built

The library is one header, so a program installs it by copying one file. It has six parts, in this
order:

| Part | Its functions | What it needs from another part, or from libnum |
|---|---|---|
| identity | `activation_identity()` | nothing |
| ReLU | `activation_relu()` | nothing |
| sigmoid | `activation_sigmoid()` and its derivative | nothing |
| tanh | `activation_tanh()` and its derivative | its derivative is 4 times the one of the sigmoid at 2x |
| GELU | `activation_gelu_with_derivative()` does the work, and the two others call it | `num_weigh()`, because the usual product of an infinity and 0 is NaN |
| softmax | `activation_softmax()` | `num_are_shifted()` and `num_largest()` |

This is the way of `activation_softmax()`:

1. It refuses a missing array, a count below 1, and two arrays that share only a part of their
   values.
2. It finds the largest score. When that isn't a finite number, there is no answer either.
3. It writes the exponential of each score less the largest one. So no exponential is above 1,
   however large the scores are.
4. It divides each exponential by their sum.

Each function stands there three times, once for each precision. So a change in one of them belongs
into the two others too.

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

## Contributing

Bug reports and pull requests are welcome.

1. Fork the repository, and create a branch for your change.
2. Make the change with a test for it, and run `.github/build.sh`, which builds the library and runs
   the tests.
3. Open a pull request that says what you changed and why.

## License

This library is licensed under the GNU General Public License v3.0. See [LICENSE](LICENSE).

## Contact

Mr. Adrián Morelos, <adrian.tech.enthusiast@gmail.com>
