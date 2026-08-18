# Bayesian Optimization for Sample-Efficient Process Tuning

A compact, reproducible study of **Bayesian optimization for noisy, expensive black-box objectives**. The project uses a Gaussian-process surrogate to model a six-dimensional process, then selects new evaluations with **Expected Improvement (EI)** or **Upper Confidence Bound (UCB)**. Both methods are benchmarked against Random and Sobol search under the same fixed evaluation budget.

The implementation is intentionally software- and optimization-focused. It does **not** model semiconductor physics or hardware internals; instead, it provides a controlled testbed for studying the same class of sample-efficiency problem that appears when physical experiments, simulations, or system evaluations are costly.

## Overview

Many engineering optimization problems can be written as `y = f(x) + noise`, where evaluating the unknown objective is expensive. When only a small number of evaluations are available, exhaustive search is impractical and gradient information may not exist.

This project asks: **Can uncertainty-aware sequential optimization find high-quality process settings with fewer evaluations than non-adaptive search?**

The primary benchmark is the maximization form of **Hartmann-6**, a nonlinear six-dimensional test function with a known optimum of approximately **3.32237**. Because the true optimum is known, optimization quality can be measured directly with simple regret.

## Methodology

1. Start each Bayesian optimization run from **10 scrambled Sobol points** in `[0,1]^6`.
2. Fit a Gaussian Process with a **Matern-5/2 kernel** to the observations collected so far.
3. Score **2,048 scrambled Sobol candidates** with Expected Improvement or Upper Confidence Bound.
4. Evaluate the highest-scoring candidate and update the surrogate.
5. Repeat until all methods consume the same **40-evaluation budget**.

The optimizer sees only noisy observations. Regret is evaluated afterward using the noise-free objective value at each sampled point, preventing lucky measurement noise from being mistaken for real progress.

### Acquisition policies

**Expected Improvement** rewards candidates likely to improve on the incumbent while retaining value for uncertain regions.

**Upper Confidence Bound** uses `UCB(x) = mean(x) + beta * std(x)` to balance exploitation and exploration.

The acquisition equations and sequential loop are implemented explicitly rather than hidden behind a one-line Bayesian-optimization package.

## Experimental Setup

| Setting | Value |
|---|---:|
| Objective | Hartmann-6, maximization form |
| Dimensions | 6 |
| Known optimum | 3.32237 |
| Initial observations | 10 |
| Total evaluation budget | 40 |
| Adaptive evaluations | 30 |
| Candidate pool per BO step | 2,048 |
| Main benchmark seeds | 20 |
| Observation noise sigma | 0.05 |
| GP kernel | Matern-5/2 |

## Results

Across **20 independent seeds**, GP-based optimization substantially reduced final regret under the same 40-evaluation budget.

| Method | Mean final regret | Median final regret | Mean best objective | Runs reaching >=85% optimum |
|---|---:|---:|---:|---:|
| GP-EI | **0.4444** | **0.4195** | **2.8780** | **70%** |
| GP-UCB | 0.5142 | 0.4790 | 2.8082 | 55% |
| Sobol | 1.5397 | 1.6079 | 1.7826 | 0% |
| Random | 1.7008 | 1.7838 | 1.6215 | 0% |

GP-EI reduced mean final regret by **73.9% versus Random Search** and **71.1% versus Sobol Search**. GP-UCB reduced mean final regret by **69.8% versus Random Search**.

A smaller six-seed robustness study at observation-noise standard deviations `0.01`, `0.05`, and `0.10` found both GP policies remained better than Random and Sobol at every tested noise level. This is treated as an exploratory robustness check, not evidence of a precise monotonic noise relationship.

Machine-readable aggregate results are stored in `results/`.

## Project Structure

```text
.
├── src/bayesopt/
│   ├── objectives.py
│   ├── surrogate.py
│   ├── acquisition.py
│   ├── sampling.py
│   ├── optimizer.py
│   ├── metrics.py
│   ├── experiment.py
│   └── plotting.py
├── experiments/
│   ├── run_benchmark.py
│   └── run_noise_study.py
├── tests/
├── results/
├── docs/methodology.md
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## Installation

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
```

## Reproducing the Experiments

```bash
python experiments/run_benchmark.py
python experiments/run_noise_study.py
```

## Testing

The repository contains **15 automated tests** covering the known Hartmann-6 optimum, input bounds, deterministic noise, GP posterior behavior, EI/UCB numerical validity, budget enforcement, best-so-far tracking, baselines, and end-to-end reproducibility.

```bash
pytest
```

GitHub Actions runs the test suite on every push and pull request.

## Design Decisions

**Why a synthetic objective instead of a dataset?** Bayesian optimization is sequential: the optimizer chooses which point to evaluate next. A fixed historical dataset cannot provide an outcome for an arbitrary new query. Hartmann-6 acts as a controllable experimental oracle and supplies known ground truth for regret measurement.

**Why a Gaussian process?** The project operates in a low-data, six-dimensional regime. A GP supplies both a prediction and posterior uncertainty, exactly the information EI and UCB need.

**Why Matern-5/2?** It allows less restrictive smoothness assumptions than an infinitely differentiable RBF kernel while remaining suitable for continuous optimization.

**Why Sobol candidates?** A low-discrepancy candidate set keeps acquisition optimization simple and inspectable and makes the separation between modeling the objective and choosing the next experiment easy to explain.

## Limitations

- Hartmann-6 is a mathematical benchmark, **not a physics-accurate manufacturing or hardware simulator**.
- The experiment is limited to six continuous variables and one scalar objective.
- Observation noise is Gaussian and homoscedastic.
- Acquisition optimization uses a finite Sobol candidate pool rather than continuous gradient-based optimization.
- Exact Gaussian processes are appropriate for this small-data setting but do not scale efficiently to very large observation sets.

## References

1. Peter I. Frazier, *A Tutorial on Bayesian Optimization*, 2018.
2. Jasper Snoek, Hugo Larochelle, Ryan P. Adams, *Practical Bayesian Optimization of Machine Learning Algorithms*, NeurIPS 2012.
3. C. E. Rasmussen and C. K. I. Williams, *Gaussian Processes for Machine Learning*, MIT Press, 2006.
4. scikit-learn, Gaussian Process documentation.
5. SciPy, Quasi-Monte Carlo / Sobol sampling documentation.

## License

Released under the MIT License.