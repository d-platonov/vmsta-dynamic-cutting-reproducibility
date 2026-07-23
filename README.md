# VMSTA Dynamic Cutting Reproducibility

## Associated manuscript

This repository accompanies V. Knopova and D. Platonov, “Convergence Rates for Euler Schemes of Lévy-Driven SDE using Dynamic Cutting.” The self-contained program in `main.cpp` implements the numerical comparisons in the manuscript.

## What the program computes

For each coupled fine and coarse simulation, the program computes

$$
Y=\sup_{0\le t\le1}
\left|X_t^{\mathrm{fine}}-X_t^{\mathrm{coarse}}\right|.
$$

The reported point estimate is the sample mean of $Y$, and therefore estimates the $L^1$ strong error $\mathbb E Y$. The program also calculates the sample variance of $Y$. It constructs a Gaussian/delta-method confidence interval on the scale $\sqrt{\mathbb E Y}$, truncates the lower root endpoint at zero, and squares both endpoints to return the interval to the $\mathbb E Y$ scale.

## Repository contents

- `main.cpp` — self-contained C++20 implementation.
- `.gitignore` — excludes local build and IDE artifacts.

## Requirements

- A C++20 compiler.
- The C++ standard library.
- No third-party dependencies.

Tested during repository validation with GCC 13.1.0 targeting `x86_64-w64-mingw32` (the MinGW toolchain bundled with CLion 2025.1.3), invoked from Ubuntu 24.04.1 LTS under WSL 2. This is a validation environment, not necessarily the environment used to generate the manuscript tables.

The seed fixes the `std::mt19937` engine state, but the C++ standard does not require random-distribution implementations to generate identical streams across all standard libraries. Small or larger numerical differences may therefore occur across compiler/runtime environments.

## Build

Compile `main.cpp` as C++20 using the compiler and build workflow appropriate to your environment. No particular compiler invocation or build system is required.

## Selecting an experiment

Select a run by editing only the existing `k_run_configuration` block in `main.cpp`. The four intended configurations are:

Ordinary smoke test:

```cpp
constexpr RunConfiguration k_run_configuration{
    ExperimentRegime::ordinary,
    10,
};
```

Ordinary paper run:

```cpp
constexpr RunConfiguration k_run_configuration{
    ExperimentRegime::ordinary,
    10'000,
};
```

Synthetic smoke test:

```cpp
constexpr RunConfiguration k_run_configuration{
    ExperimentRegime::synthetic_window,
    10,
};
```

Synthetic paper run:

```cpp
constexpr RunConfiguration k_run_configuration{
    ExperimentRegime::synthetic_window,
    10'000,
};
```

The ordinary regime runs the ordinary sigma and alpha grids defined in the source. The synthetic-window regime uses

$$
\sigma=0.6,\qquad C=10,\qquad
\alpha=0.1,0.2,\ldots,1.6.
$$

## Fixed numerical parameters

The source fixes the following parameters:

- Time horizon: $T=1.0$.
- Initial value: $X_0=0.0$.
- Expected fine jump count: $64{,}000$.
- Expected coarse jump count: $4{,}000$.
- Random seed: $2026$.
- Gaussian 97.5% quantile: $1.95996$.
- Ordinary sigma grid: $0.0, 0.25, 0.4999$.
- Ordinary alpha grid: $0.1, 0.2, 0.3, 0.4, 0.5, 1.0, 1.5, 1.6, 1.7, 1.8, 1.9$.
- Synthetic sigma: $0.6$.
- Synthetic alpha grid: $0.1, 0.2, \ldots, 1.6$.
- Synthetic window multiplier: $C=10.0$.

## Running and output

Run the resulting executable using the workflow appropriate to your environment.

Rows are printed to standard output. Each row contains sigma, method, alpha, path count, the $L^1$ point estimate, and the lower and upper endpoints of the 95% confidence interval.

Paper runs are computationally expensive relative to smoke tests. Run a 10-path smoke configuration first; no general runtime estimate is asserted here.

## Reference output

No reference-output file is included because the complete validated synthetic output rows are not present in the local `main.cpp`. In accordance with the reproducibility scope, no new 10,000-path run was used as a substitute. When validated full-precision output becomes available, it should contain the synthetic $\sigma=0.6$, 10,000-path experiment; manuscript values may be rounded for presentation.
