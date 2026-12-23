# libactivation

| **Language** | **Coverage** |
|---|---|
| ![C11](.github/language.svg) | [![coverage](.github/coverage.svg)](https://github.com/adrian-tech-enthusiast/libactivation/actions/workflows/unit-tests.yml) |

A C library with the activation functions of neural networks: sigmoid, tanh, ReLU, GELU, softmax and
the identity. It is one header, so the compiler can place each function's code where it is called.

## Features

- **Three precisions:** each function comes for `double`, for `float` with the suffix `f`, and for
  `long double` with the suffix `l`: `isigmoid()`, `isigmoidf()` and `isigmoidl()`.
- **Derivatives for training:** sigmoid, tanh and GELU have theirs, such as `isigmoid_derivative()`.
- **Softmax for large scores:** it stays finite when a score is too large for `exp()`.
- **Nothing to link:** no library file, no global state, no allocation.

## Requirements

You need a C compiler, such as `gcc` or `clang`, and the math library that comes with it.

## Installation

The library is one header, `activation.h`: each function is `static inline`, so there is nothing to
link. The newest version is on the
[releases page](https://github.com/adrian-tech-enthusiast/libactivation/releases). These commands
install version 1.2.0:

```bash
VERSION=v1.2.0
sudo curl -fL https://raw.githubusercontent.com/adrian-tech-enthusiast/libactivation/$VERSION/include/activation.h -o /usr/local/include/activation.h
```

## Usage

### Example 1: one value

```c
#include <activation.h>
#include <stdio.h>

int main(void) {
  const double input = -0.5;
  printf("sigmoid: %f\n", isigmoid(input));
  printf("tanh:    %f\n", itanh(input));
  printf("ReLU:    %f\n", irelu(input));
  printf("GELU:    %f\n", igelu(input));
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

Softmax turns scores into probabilities: all are positive, and they add up to 1. It returns NULL,
and writes nothing, for a NULL array or a length below 1.

```c
#include <activation.h>
#include <stdio.h>

int main(void) {
  const double scores[] = {1.0, 2.0, 3.0};
  double probabilities[3];
  if (isoftmax(scores, probabilities, 3) == NULL) {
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
| `double isigmoid(double x)`, `double isigmoid_derivative(double x)` | sigmoid, 1 / (1 + e^-x) |
| `double itanh(double x)`, `double itanh_derivative(double x)` | the hyperbolic tangent |
| `double igelu(double x)`, `double igelu_derivative(double x)` | GELU, x times the normal distribution's probability below x |
| `double irelu(double x)` | ReLU: x when it is positive, otherwise 0 |
| `double identity(double x)` | x itself |
| `double *isoftmax(const double *x, double *output, int len)` | softmax of `len` scores into `output` |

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
