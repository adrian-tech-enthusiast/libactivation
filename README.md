# libactivation

| **Language** | **Coverage** |
|---|---|
| ![C11](.github/language.svg) | [![coverage](.github/coverage.svg)](https://github.com/adrian-tech-enthusiast/libactivation/actions/workflows/unit-tests.yml) |

A C library with the activation functions of neural networks: sigmoid, tanh, ReLU, GELU, softmax and
the identity. They follow the book [Deep Learning](https://www.deeplearningbook.org) and the
[paper on GELU](https://arxiv.org/abs/1606.08415). The library is headers alone, so the compiler can
place each function's code where it is called.

## Features

- **Three precisions:** each function comes for `double`, for `float` with the suffix `f`, and for
  `long double` with the suffix `l`: `activation_sigmoid()`, `activation_sigmoidf()` and
  `activation_sigmoidl()`. Each precision has a header of its own.
- **Derivatives for training:** sigmoid, tanh and GELU have theirs, such as
  `activation_sigmoid_derivative()`. `activation_gelu_with_derivative()` gives the GELU and its
  derivative together, in about 40 % less time. ReLU and softmax need no function: the derivative of
  ReLU is 1 above 0 and 0 below it, and with the cross-entropy as the loss, the gradient of a score
  is its probability less its target.
- **The derivative out of the output:** a network that has kept what the sigmoid or tanh gave needs
  no input for the derivative: `activation_tanh_derivative_from_output()`.
- **Softmax for large scores:** it stays finite when a score is too large for `exp()`.
- **A reason for each refusal:** softmax answers with a status, and `activation_status_text()` has a
  sentence for it. When the scores have no answer, every probability is NaN, so no old one can
  be taken for a new one.
- **Nothing to link but the math library:** no library file, no global state, no allocation. Only
  the functions of the C library leave a trace: `exp()` and `erfc()` may set `errno` and the
  floating-point flags when a result is too small for its type.
- **Several threads** can use it at the same time: no function keeps a state.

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

You need a C compiler, such as `gcc` or `clang`, and the math library that comes with it. These
libraries come first, because this one includes headers of both:

| Library | Version | What it does here |
|---|---|---|
| [libnum](https://github.com/adrian-tech-enthusiast/libnum#installation) | [2.2.1](https://github.com/adrian-tech-enthusiast/libnum/releases/tag/v2.2.1) or later | finds the largest score, and multiplies by a density that may be 0, header only |
| [liballocator](https://github.com/adrian-tech-enthusiast/liballocator#installation) | [4.3.0](https://github.com/adrian-tech-enthusiast/liballocator/releases/tag/v4.3.0) or later | whether an array can have so many scores, and whether two arrays overlap, only its headers |

Only the tests need [libtest](https://github.com/adrian-tech-enthusiast/libtest), and
`.github/build.sh` fetches it.

## Installation

The library is four headers: each function is `static inline`, so there is no library file. The
newest version is on the
[releases page](https://github.com/adrian-tech-enthusiast/libactivation/releases). These commands
install version 4.0.1:

```bash
VERSION=v4.0.1
for header in activation activation_float activation_long_double activation_status_codes; do
  sudo curl -fL https://raw.githubusercontent.com/adrian-tech-enthusiast/libactivation/$VERSION/include/$header.h -o /usr/local/include/$header.h
done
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
the array of the scores. The answer says whether it worked:

| Status | When | What stands in the output |
|---|---|---|
| `ACTIVATION_OK` | it worked | the probabilities |
| `ACTIVATION_BAD_ARGUMENT` | an array is NULL, the count is 0 or too large for any array, or the two arrays share only a part of their values | what was there before |
| `ACTIVATION_NOT_FINITE` | a score is NaN or +infinity, or every score is -infinity | NaN for every probability |

```c
#include <stdio.h>
#include <activation.h>

int main(void) {
  const double scores[] = {1.0, 2.0, 3.0};
  double probabilities[3];
  enum activation_status status = activation_softmax(scores, probabilities, 3);
  if (status != ACTIVATION_OK) {
    const char *text = activation_status_text(status);
    fprintf(stderr, "softmax: %s\n", text);
    return 1;
  }
  printf("%f %f %f\n", probabilities[0], probabilities[1], probabilities[2]);
  return 0;
}
```

It prints `0.090031 0.244728 0.665241`.

### Example 3: a derivative

There are two ways to the derivative of the sigmoid and of tanh. Out of the input, it keeps its
digits. Out of the output, it needs no `exp()`, but an output that is nearly 1 has lost digits:

```c
#include <stdio.h>
#include <activation.h>

int main(void) {
  const double inputs[] = {0.5, 20.0};
  for (int i = 0; i < 2; i++) {
    double output = activation_tanh(inputs[i]);
    double from_input = activation_tanh_derivative(inputs[i]);
    double from_output = activation_tanh_derivative_from_output(output);
    printf("tanh(%g): %g or %g\n", inputs[i], from_input, from_output);
  }
  return 0;
}
```

It prints:

```text
tanh(0.5): 0.786448 or 0.786448
tanh(20): 1.69934e-17 or 0
```

### Compiling

Save an example as `my_program.c`, and compile it:

```bash
gcc -o my_program my_program.c -lm
```

## API

A program includes `activation.h`, and the two others only when it calculates with these types. Each
header describes its functions:

| Header | What it has |
|---|---|
| [`activation.h`](include/activation.h) | the functions for `double`, with their definitions and sources |
| [`activation_float.h`](include/activation_float.h) | the same for `float`, with the suffix `f` |
| [`activation_long_double.h`](include/activation_long_double.h) | the same for `long double`, with the suffix `l` |
| [`activation_status_codes.h`](include/activation_status_codes.h) | what softmax can answer; the three others include it |

The ones for `double`:

| Function | What it does |
|---|---|
| `double activation_sigmoid(double x)`, `double activation_sigmoid_derivative(double x)` | sigmoid, 1 / (1 + e^-x) |
| `double activation_tanh(double x)`, `double activation_tanh_derivative(double x)` | the hyperbolic tangent |
| `double activation_sigmoid_derivative_from_output(double output)`, `double activation_tanh_derivative_from_output(double output)` | the derivatives out of what the function gave: `output * (1 - output)` and `1 - output * output` |
| `double activation_gelu(double x)`, `double activation_gelu_derivative(double x)` | GELU, x times the normal distribution's probability below x |
| `double activation_gelu_with_derivative(double x, double *derivative_out)` | GELU, and its derivative in `*derivative_out`; NULL leaves the derivative out |
| `double activation_relu(double x)` | ReLU: x when it is positive, otherwise 0 |
| `double activation_identity(double x)` | x itself, for a layer without a function |
| `typedef double (*activation_function)(double x)` | the type of all of these with one number, for a program that lets its caller choose one |
| `enum activation_status activation_softmax(const double *scores, double *probabilities_out, size_t count)` | softmax of `count` scores into `probabilities_out` |
| `const char* activation_status_text(enum activation_status status)` | the sentence for a status |

The names for the three types. Each function takes and gives numbers of its own type:

| `double` | `float` | `long double` |
|---|---|---|
| `activation_identity()` | `activation_identityf()` | `activation_identityl()` |
| `activation_relu()` | `activation_reluf()` | `activation_relul()` |
| `activation_sigmoid()` | `activation_sigmoidf()` | `activation_sigmoidl()` |
| `activation_sigmoid_derivative()` | `activation_sigmoid_derivativef()` | `activation_sigmoid_derivativel()` |
| `activation_sigmoid_derivative_from_output()` | `activation_sigmoid_derivative_from_outputf()` | `activation_sigmoid_derivative_from_outputl()` |
| `activation_tanh()` | `activation_tanhf()` | `activation_tanhl()` |
| `activation_tanh_derivative()` | `activation_tanh_derivativef()` | `activation_tanh_derivativel()` |
| `activation_tanh_derivative_from_output()` | `activation_tanh_derivative_from_outputf()` | `activation_tanh_derivative_from_outputl()` |
| `activation_gelu()` | `activation_geluf()` | `activation_gelul()` |
| `activation_gelu_derivative()` | `activation_gelu_derivativef()` | `activation_gelu_derivativel()` |
| `activation_gelu_with_derivative()` | `activation_gelu_with_derivativef()` | `activation_gelu_with_derivativel()` |
| `activation_softmax()` | `activation_softmaxf()` | `activation_softmaxl()` |

The functions whose names begin with `activation_internal_` can change in each version.

## How it is built

Each of the three headers with functions has the same six parts, in this order:

| Part | Its functions | What it needs from another part, from libnum or from liballocator |
|---|---|---|
| identity | `activation_identity()` | nothing |
| ReLU | `activation_relu()` | nothing |
| sigmoid | `activation_sigmoid()` and its two derivatives | nothing |
| tanh | `activation_tanh()` and its two derivatives | the one out of the input is 4 times the one of the sigmoid at 2x |
| GELU | `activation_gelu_with_derivative()` does the work, and the two others call it | `num_weigh()`, because the usual product of an infinity and 0 is NaN |
| softmax | `activation_softmax()` | `num_largest()`, `num_is_finite()`, `num_fill()`, `allocator_is_possible()` and `allocator_are_overlapping()` |

This is the way of `activation_softmax()`:

1. It refuses a missing array, a count of 0, a count that no array can have, and two arrays that
   share only a part of their values.
2. It finds the largest score. When that isn't a finite number, there is no answer either, and every
   probability becomes NaN.
3. It writes the exponential of each score less the largest one. So no exponential is above 1,
   however large the scores are.
4. It divides each exponential by their sum.

Each function stands in all three, once for each precision. So a change in one of them belongs into
the two others too.

## Upgrading

[UPGRADING.md](UPGRADING.md) says what a program has to change for each new major version.

## Contributing

Bug reports and pull requests are welcome.

1. Fork the repository, and create a branch for your change.
2. Make the change with a test for it, and run `.github/build.sh`, which builds the library and runs
   the tests.
3. Open a pull request that says what you changed and why.

What you send in comes under Apache-2.0 too, as section 5 of the license says.

## License

[Apache License 2.0](LICENSE), from version 3.1.0 on. You may use, change and pass on the library,
also in a program that is closed or sold. The license, the copyright lines and [NOTICE](NOTICE) have
to stay with it, and a file that you change has to say so. The versions before stay under the GNU
General Public License v3.0.

To credit the library, name it with its author and its address:

> libactivation by Adrián Morelos,
> https://github.com/adrian-tech-enthusiast/libactivation

[CITATION.cff](CITATION.cff) has the same for a program that writes a list of references.

## Contact

Mr. Adrián Morelos, <adrian.tech.enthusiast@gmail.com>
