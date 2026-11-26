<div align="center">

# Machine learning and physics-informed modelling for chemical and materials engineers

## Volume III: Gaussian processes, Bayesian optimization and physics-informed models

**An open book of executed notebooks on models that report their own uncertainty, choose the next
experiment, and take a differential equation or a balance as part of the model, with every method
written out in NumPy and checked against an exact result.**

[![tests](https://github.com/ktwyw/engml-3-frontier/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/engml-3-frontier/actions/workflows/tests.yml)
[![book](https://github.com/ktwyw/engml-3-frontier/actions/workflows/book.yml/badge.svg)](https://ktwyw.github.io/engml-3-frontier/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Notebooks](https://img.shields.io/badge/notebooks-36%20executed-brightgreen.svg)](#whats-inside)
[![Code: MIT](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)
[![Text: CC BY 4.0](https://img.shields.io/badge/text-CC%20BY%204.0-lightgrey.svg)](DATA_LICENSE.md)

<img src="docs/images/bayesian_optimization.gif" width="820" alt="A sequential search on a synthetic yield curve with two peaks: a Gaussian process is fitted to the runs made so far, and the next run is placed at the maximum of the expected improvement">

<sub>A sequential search on a synthetic yield curve with two peaks. Left: the runs made so far and the Gaussian process fitted to them. Right: the expected improvement, whose maximum is the next run. Starting from two runs beside the lower peak, the search finds the higher one (Lecture 5). (<code>scripts/make_readme_animation.py</code>)</sub>

</div>

Experiments in chemical and materials engineering are expensive, and the laws behind them are
partly known. This volume teaches methods that use both facts. A Gaussian process fits a few
measurements and states how uncertain it is between them; that uncertainty decides where the next
experiment is most useful. A differential equation can be imposed on a smooth trial function, so
that a concentration profile, or a parameter of the equation, follows from a handful of values. A
rate law can be sought directly in concentration data, or learned as the one unknown part of a
balance that is otherwise exact. The book has **18 lectures in six parts**, each an executed
notebook with **two figures and three exercises**, **worked solutions** in
[`solutions/`](solutions), a small tested Python package (**`engml_3_frontier`**) whose core
needs NumPy alone, and a list of **[suggested references](docs/references.md)**. It follows
[Volume I](https://github.com/ktwyw/engml-1-foundations) and
[Volume II](https://github.com/ktwyw/engml-2-applied) and can be read without them by a reader who
knows NumPy, least squares and the reaction–diffusion equation.

> **Start in 60 seconds:** open [Lecture 0](notebooks/part1_gaussian_processes/00_stationary_kernels_bochner_and_function_priors.ipynb) here on GitHub (the notebooks are stored with
> their outputs): three kernels, the smoothness they assume, and what that does to an
> interpolation through eight points.

> **Status:** version 1.0.0. All 18 lectures are written, each with executed worked solutions.
> This is the third of three volumes.

## Why this book?

- **No black boxes.** Gaussian process regression, the acquisition functions, the derivatives of
  a network, the collocation solvers, sparse regression and the reactor solver are each written out
  in a few dozen lines of NumPy in the `engml_3_frontier` package, and each lecture repeats by hand
  the calculation of the function it uses and prints the difference.
- **Every method is checked.** The problems are chosen so that the answer is known: a
  reaction–diffusion profile is $\cosh(\phi x)/\cosh\phi$, an effectiveness factor is
  $\tanh\phi/\phi$, a rate law is the one that generated the data.
- **Plain names for the methods.** The "physics-informed networks" of this volume are linear
  least-squares problems on a fixed set of smooth basis functions, and the book says so. They show
  the idea, and its accuracy, without the training of a deep network.
- **Pictures beside the theory.** Two figures in every lecture, computed in the notebook.
- **Honest about what the results show.** All data are synthetic and labelled so. Where a method
  fails or an example flatters it, the lecture says so: a constrained search proposes infeasible
  runs; regression on integrals fails at high noise in most repetitions; the capstone search
  succeeds on its first run because its test surface is simple; a conformal interval covers 86.5 %
  against a target of 90 %.

## What the checks show

<p align="center">
<img src="docs/images/checks_11.png" width="820" alt="The effectiveness factor of a catalyst slab against the Thiele modulus, computed and exact, and its error against the number of modes of the trial function">
</p>

The effectiveness factor of a catalyst slab computed by `engml_3_frontier.pinn.solve_hard_bc_thiele_pinn`
against the exact $\tanh\phi/\phi$, and its error against the number of modes
([Lecture 11](notebooks/part4_collocation/11_hard_boundary_ansatze_and_stiff_pinn_diagnostics.ipynb)). The table collects checks of this kind from the lectures and, in its last
rows, comparisons between methods on synthetic problems.

| Check | Computed | Reference | Agreement |
|---|---|---|---|
| Kernels from their spectral densities | numerical inverse Fourier transform | the kernel | 4 × 10⁻¹⁴ (squared exponential), 4 × 10⁻⁸ (Matérn-5/2), 6 × 10⁻⁷ (Matérn-3/2) |
| Gaussian process regression | Cholesky factorization and two triangular solves | $\mathbf{K}_y\boldsymbol{\alpha} = \mathbf{y}$ | residual 2 × 10⁻¹⁶ |
| The same, repeated by hand in the notebook | posterior mean and standard deviation | the library | identical |
| Posterior at and far from the data | standard deviation 10⁻⁶ at a data point; 1.25 far away | the noise level; the prior value | as stated |
| Expected improvement | derivatives with respect to mean and standard deviation | finite differences | 2 × 10⁻¹¹ |
| Derivatives of a tanh network with respect to its input | closed formulas, first to third | central differences | 1 × 10⁻⁸, 4 × 10⁻⁸, 3 × 10⁻⁷ |
| Reaction–diffusion in a catalyst slab, $\phi = 2.5$ | collocation with 28 Gaussian basis functions | $\cosh(\phi x)/\cosh\phi$ | 3 × 10⁻⁸ |
| $u'' = -\pi^2\sin\pi x$ | collocation, 28 unknowns | $\sin\pi x$ | 5 × 10⁻¹¹ (second-order finite differences on 28 nodes: 1.1 × 10⁻³) |
| Effectiveness factor, $\phi$ from 0.5 to 5 | trial function with built-in boundary conditions, 10 modes | $\tanh\phi/\phi$ | 2 × 10⁻¹⁶ to 3 × 10⁻¹⁴ |
| Effectiveness factor of a sphere, $\phi = 2.5$ | the same method in spherical coordinates | exact result | 2 × 10⁻¹⁴ |
| Thiele modulus from five exact interior values | search with golden-section refinement | 2.3567 | 7 × 10⁻⁶ |
| Rate law $-0.45\,C - 1.2\,C^2$ from exact derivatives | thresholded least squares | the two coefficients | 10⁻¹⁵ |
| Steady state of a stirred tank with a learned rate, $\tau$ from 0.001 to 8 s | hybrid model | solution with the true rate | 8 × 10⁻⁹ to 3 × 10⁻⁴ mol/L |
| Sensitivities of the steady state | implicit function theorem | perturbed solutions of the balance | 6 × 10⁻⁹ and 1 × 10⁻⁷ (relative) |
| Reconstruction of a function from 2 values | largest error 0.066 | with 4 slopes added: 0.0045 | 15 times smaller |
| A response from 4 expensive values | RMSE 0.365 | with 35 values of a cheap model added: 0.043 | 8.5 times smaller |
| Sequential search, 8 runs, one variable | regret 3.6 × 10⁻⁴ | 8 equally spaced runs: 5.2 × 10⁻³ | 15 times smaller |
| Boundary in two dimensions, 17 runs | straddle design: 97.5 % of the grid on the correct side | design by variance: 90.0 % | – |
| Rate law from noisy concentrations, 20 repetitions | regression on integrals: correct up to a noise of 0.005 to 0.012 mol/L | on finite differences: up to 0.002 to 0.005 | fails at 0.025 and above |
| Capstone, 14 runs on a synthetic surface | sequential search: 99.4 % of the maximum | random runs: 86.9 %; 4 × 4 grid: 79.4 % | see Scope and limitations |
| Capstone, conformal intervals with a target of 90 % | 86.5 % of 525 test points | 90 % | within the scatter of one split of 100 calibration points |

The 156 checks of the whole package, with their values, are listed in [docs/validation.md](docs/validation.md).

## Gallery

Each lecture has two figures; one from each is shown here.

| | |
|---|---|
| <img src="docs/images/gallery_00.png" width="400" alt="Three stationary kernels and their spectral densities"><br>Three stationary kernels and their spectral densities ([Lecture 0](notebooks/part1_gaussian_processes/00_stationary_kernels_bochner_and_function_priors.ipynb)) | <img src="docs/images/gallery_01.png" width="400" alt="A Gaussian process on nine points of a viscosity curve: the standard deviation is largest between the data"><br>A Gaussian process on nine points of a viscosity curve: the standard deviation is largest between the data ([Lecture 1](notebooks/part1_gaussian_processes/01_cholesky_gaussian_process_regression_and_kriging.ipynb)) |
| <img src="docs/images/gallery_02.png" width="400" alt="The log marginal likelihood chooses a length-scale close to the one with the smallest test error"><br>The log marginal likelihood chooses a length-scale close to the one with the smallest test error ([Lecture 2](notebooks/part1_gaussian_processes/02_gp_marginal_likelihood_and_hyperparameter_tuning.ipynb)) | <img src="docs/images/gallery_03.png" width="400" alt="Reconstruction of a function from two values, and from two values with four slopes"><br>Reconstruction of a function from two values, and from two values with four slopes ([Lecture 3](notebooks/part1_gaussian_processes/03_derivative_informed_gp_thermodynamic_slopes.ipynb)) |
| <img src="docs/images/gallery_04.png" width="400" alt="A two-level model: a cheap model supplies the shape and a few expensive values the level"><br>A two-level model: a cheap model supplies the shape and a few expensive values the level ([Lecture 4](notebooks/part1_gaussian_processes/04_physics_boundary_conditioned_and_multifidelity_gp.ipynb)) | <img src="docs/images/gallery_05.png" width="400" alt="A search with the upper confidence bound stays at a local peak, or leaves it, depending on one weight"><br>A search with the upper confidence bound stays at a local peak, or leaves it, depending on one weight ([Lecture 5](notebooks/part2_bayesian_optimization/05_bayesian_optimization_expected_improvement_and_ucb.ipynb)) |
| <img src="docs/images/gallery_06.png" width="400" alt="Locating a boundary in two dimensions: the straddle design against a design by variance"><br>Locating a boundary in two dimensions: the straddle design against a design by variance ([Lecture 6](notebooks/part2_bayesian_optimization/06_active_phase_boundary_and_level_set_discovery.ipynb)) | <img src="docs/images/gallery_07.png" width="400" alt="A constrained search still proposes infeasible runs (shaded region)"><br>A constrained search still proposes infeasible runs (shaded region) ([Lecture 7](notebooks/part2_bayesian_optimization/07_batch_and_constrained_bayesian_optimization.ipynb)) |
| <img src="docs/images/gallery_08.png" width="400" alt="A network with ReLU units has no second derivative; derivatives grow with the scale of the input weights"><br>A network with ReLU units has no second derivative; derivatives grow with the scale of the input weights ([Lecture 8](notebooks/part3_networks/08_differentiable_tanh_mlps_and_exact_spatial_autodiff.ipynb)) | <img src="docs/images/gallery_09.png" width="400" alt="Finite differences: truncation error against rounding error, for the first and second derivative"><br>Finite differences: truncation error against rounding error, for the first and second derivative ([Lecture 9](notebooks/part3_networks/09_numerical_differentiation_tradeoffs_and_elms.ipynb)) |
| <img src="docs/images/gallery_10.png" width="400" alt="Collocation with Gaussian basis functions: the width of the basis, and the error against finite differences"><br>Collocation with Gaussian basis functions: the width of the basis, and the error against finite differences ([Lecture 10](notebooks/part4_collocation/10_collocation_pinns_for_reaction_diffusion_bvps.ipynb)) | <img src="docs/images/gallery_11.png" width="400" alt="Concentration profiles in a catalyst slab, and the coefficients of a trial function that satisfies the boundary conditions"><br>Concentration profiles in a catalyst slab, and the coefficients of a trial function that satisfies the boundary conditions ([Lecture 11](notebooks/part4_collocation/11_hard_boundary_ansatze_and_stiff_pinn_diagnostics.ipynb)) |
| <img src="docs/images/gallery_12.png" width="400" alt="The Thiele modulus estimated from five noisy sensor values, over repeated noise"><br>The Thiele modulus estimated from five noisy sensor values, over repeated noise ([Lecture 12](notebooks/part4_collocation/12_inverse_pinns_parameter_estimation_from_sensors.ipynb)) | <img src="docs/images/gallery_13.png" width="400" alt="Sparse regression of a rate law: the range of thresholds that returns the true two terms"><br>Sparse regression of a rate law: the range of thresholds that returns the true two terms ([Lecture 13](notebooks/part5_rate_laws/13_sparse_identification_of_reaction_kinetics_sindy.ipynb)) |
| <img src="docs/images/gallery_14.png" width="400" alt="Regression on integrals tolerates more noise than regression on finite differences, and has its own limit"><br>Regression on integrals tolerates more noise than regression on finite differences, and has its own limit ([Lecture 14](notebooks/part5_rate_laws/14_integral_and_weak_form_galerkin_sindy_under_noise.ipynb)) | <img src="docs/images/gallery_15.png" width="400" alt="A hybrid reactor model stays accurate outside the range of the data; two direct fits do not"><br>A hybrid reactor model stays accurate outside the range of the data; two direct fits do not ([Lecture 15](notebooks/part5_rate_laws/15_hybrid_grey_box_reactor_modelling_and_udes.ipynb)) |
| <img src="docs/images/gallery_16.png" width="400" alt="The sensitivity of a steady state from the implicit function theorem, and by differencing"><br>The sensitivity of a steady state from the implicit function theorem, and by differencing ([Lecture 16](notebooks/part6_capstone/16_implicit_sensitivity_and_parametric_pde_operators.ipynb)) | <img src="docs/images/gallery_17.png" width="400" alt="The capstone: ten runs chosen on a synthetic yield surface over temperature and composition"><br>The capstone: ten runs chosen on a synthetic yield surface over temperature and composition ([Lecture 17](notebooks/part6_capstone/17_capstone_autonomous_self_driving_catalyst_lab.ipynb)) |

## Installation

```bash
git clone https://github.com/ktwyw/engml-3-frontier.git
cd engml-3-frontier
pip install -e ".[book]"
jupyter lab
```

The distribution is called `engml-3-frontier` and is imported as `engml_3_frontier`; the packages
of Volumes I and II (`engml_1_foundations`, `engml_2_applied`) can be installed beside it. The
notebooks also run without installation: each one adds the repository root to the path if the
package is not installed, and installs it from GitHub when it is opened on Google Colab. The package
needs NumPy alone; Matplotlib is used for the figures.

## Quick start

```python
import numpy as np
from engml_3_frontier import bo_active, kernels_gp, pinn, sindy_ude

# Gaussian process regression on five points (Lecture 1)
x = np.array([0.0, 0.5, 1.0, 2.0, 3.0])
gp = kernels_gp.GaussianProcessRegressor(length_scale=1.0, sigma_f=1.0, sigma_n=1e-4, kernel="matern52").fit(x, np.sin(x))
mean, std = gp.predict(np.array([1.5, 6.0]))
mean, std                                                       # [0.986, -0.006], [0.258, 1.000]: sin(1.5) = 0.997; far from the data, the prior

# where to measure next: the expected improvement (Lecture 5)
grid = np.linspace(0.0, 3.0, 301)
mu, sd = gp.predict(grid)
grid[np.argmax(bo_active.expected_improvement(mu, sd, y_best=np.sin(x).max(), xi=0.01))]   # 1.56

# reaction and diffusion in a catalyst slab, u'' = phi^2 u, u'(0) = 0, u(1) = 1 (Lecture 11)
sol = pinn.solve_hard_bc_thiele_pinn(np.linspace(0.0, 1.0, 51), phi=2.0, n_modes=10)
sol["effectiveness_factor"], np.tanh(2.0) / 2.0                 # 0.48201379, 0.48201379

# a rate law from data: dC/dt = -0.45 C - 1.2 C^2 (Lecture 13)
C = np.linspace(0.1, 2.0, 60)
library = np.column_stack([np.ones_like(C), C, C**2, C**3, C**4])
sindy_ude.sindy_stlsq(library, -0.45 * C - 1.2 * C**2, threshold=0.1)   # [0, -0.45, -1.2, 0, 0]
```

## What's inside

**Part I. Gaussian processes**

| Lecture | Topics | Checked against |
|---|---|---|
| [0. Gaussian process priors and stationary kernels](notebooks/part1_gaussian_processes/00_stationary_kernels_bochner_and_function_priors.ipynb) | three stationary kernels; smoothness of the functions they describe; spectral densities and Bochner's theorem; length-scale and conditioning | numerical Fourier transforms of the spectral densities; $k(0)$ as the integral of the density |
| [1. Gaussian process regression by Cholesky factorization](notebooks/part1_gaussian_processes/01_cholesky_gaussian_process_regression_and_kriging.ipynb) | posterior mean and variance; the Cholesky factorization and two triangular solves; a viscosity curve over 5.5 decades; the noise term | exact interpolation at the data; return to the prior far from them |
| [2. The marginal likelihood and automatic relevance determination](notebooks/part1_gaussian_processes/02_gp_marginal_likelihood_and_hyperparameter_tuning.ipynb) | the data-fit and complexity terms of the marginal likelihood; choice of the length-scale; one length-scale per input | the error on test points, which the marginal likelihood does not use |
| [3. Gaussian processes with derivative observations](notebooks/part1_gaussian_processes/03_derivative_informed_gp_thermodynamic_slopes.ipynb) | covariances between values and slopes; the joint covariance matrix and the sign of its blocks; reconstruction from few values and several slopes | symmetry and positive eigenvalues of the joint matrix; the function that generated the data |
| [4. Boundary conditions and multi-fidelity models](notebooks/part1_gaussian_processes/04_physics_boundary_conditioned_and_multifidelity_gp.ipynb) | boundary conditions as derivative observations; the two-level model $f_H = \rho f_L + \delta$; how many expensive runs a cheap model replaces | the exact profile of a catalyst slab; the functions that generated the data |

**Part II. Bayesian optimization and active learning**

| Lecture | Topics | Checked against |
|---|---|---|
| [5. Bayesian optimization: three acquisition functions](notebooks/part2_bayesian_optimization/05_bayesian_optimization_expected_improvement_and_ucb.ipynb) | probability of improvement, expected improvement, upper confidence bound; a sequential search of eight runs; leaving a local maximum | closed-form limits of the expected improvement; the maximum of the curve |
| [6. Locating a boundary: the straddle design](notebooks/part2_bayesian_optimization/06_active_phase_boundary_and_level_set_discovery.ipynb) | locating where a response crosses a threshold; the straddle score; comparison with a variance design; a boundary in two dimensions | the equivalence of a positive score and a 95 % interval that contains the threshold |
| [7. Batches of experiments and constraints](notebooks/part2_bayesian_optimization/07_batch_and_constrained_bayesian_optimization.ipynb) | batches by the Kriging-believer rule; expected improvement times probability of feasibility; counting infeasible runs | limits for certainly feasible and certainly infeasible candidates; the constrained optimum |

**Part III. Differentiable networks and numerical derivatives**

| Lecture | Topics | Checked against |
|---|---|---|
| [8. A differentiable network and its exact derivatives](notebooks/part3_networks/08_differentiable_tanh_mlps_and_exact_spatial_autodiff.ipynb) | a network with one hidden layer of tanh units; its first three derivatives with respect to the input; why ReLU units fail for second-order equations | central finite differences |
| [9. Finite differences, rounding error and networks with a fixed hidden layer](notebooks/part3_networks/09_numerical_differentiation_tradeoffs_and_elms.ipynb) | truncation and rounding errors of finite differences; optimal steps; a network with a fixed hidden layer fitted by least squares; accuracy of its derivatives | the estimates $\varepsilon^{1/3}$ and $\varepsilon^{1/4}$; exact derivatives of the test function |

**Part IV. Physics-informed collocation**

| Lecture | Topics | Checked against |
|---|---|---|
| [10. Physics-informed collocation for boundary-value problems](notebooks/part4_collocation/10_collocation_pinns_for_reaction_diffusion_bvps.ipynb) | a linear boundary-value problem as least squares on Gaussian basis functions; weighted boundary conditions; the width of the basis | $\cosh(\phi x)/\cosh\phi$; second-order finite differences |
| [11. Boundary conditions built into the trial function](notebooks/part4_collocation/11_hard_boundary_ansatze_and_stiff_pinn_diagnostics.ipynb) | a trial function that satisfies the boundary conditions for any coefficients; the effectiveness factor; comparison with weighted boundary conditions | $\tanh\phi/\phi$ and its limits; the exact result for a sphere |
| [12. Inverse problems: a transport parameter from a few sensors](notebooks/part4_collocation/12_inverse_pinns_parameter_estimation_from_sensors.ipynb) | a parameter of a differential equation from five interior values; elimination of the linear coefficients; noise; sensor positions without information | the value that generated the data; repeated noise |

**Part V. Rate laws from data and hybrid models**

| Lecture | Topics | Checked against |
|---|---|---|
| [13. Rate laws from data by sparse regression](notebooks/part5_rate_laws/13_sparse_identification_of_reaction_kinetics_sindy.ipynb) | a library of candidate rate terms; sequentially thresholded least squares; comparison with the lasso; the threshold; collinear data | the rate constants and stoichiometry that generated the data |
| [14. Sparse regression on integrals for noisy data](notebooks/part5_rate_laws/14_integral_and_weak_form_galerkin_sindy_under_noise.ipynb) | noise amplification by finite differences; regression on running integrals; the weak form with test functions | the rate constant that generated the data, over repeated noise |
| [15. Hybrid reactor models: an exact balance with a learned rate](notebooks/part5_rate_laws/15_hybrid_grey_box_reactor_modelling_and_udes.ipynb) | an exact balance with a learned rate; a Gaussian process for the rate; bisection for the steady state; behaviour outside the data | the steady state for the true rate; the limits of short and long residence time |

**Part VI. Sensitivities and a capstone**

| Lecture | Topics | Checked against |
|---|---|---|
| [16. Sensitivities by the implicit function theorem, and a parametric surrogate](notebooks/part6_capstone/16_implicit_sensitivity_and_parametric_pde_operators.ipynb) | sensitivities of a steady state by the implicit function theorem; a turning point; a surrogate for the solution as a function of a parameter | perturbed solutions of the balance; exact profiles at values not used in the fit |
| [17. Capstone: a closed-loop search on a synthetic catalyst surface](notebooks/part6_capstone/17_capstone_autonomous_self_driving_catalyst_lab.ipynb) | projection onto the carbon balance; a Gaussian process and the expected improvement over temperature and composition; a distance check; conformal intervals | the maximum of the synthetic surface; random runs and a grid |

Each lecture has the same sections: principles and governing equations, a numerical walkthrough, a
worked case, a study of the sensitivity to the parameters, the calculation of the package repeated
by hand, and three exercises (verify a result, find how the method fails, write it yourself) with
worked solutions in [`solutions/`](solutions).

## The `engml_3_frontier` package

| Module | Purpose |
|---|---|
| `kernels_gp` | squared-exponential and Matérn kernels, a kernel with one length-scale per input, and their spectral densities; Gaussian process regression by Cholesky factorization with the log marginal likelihood; a Gaussian process with derivative observations in one dimension; a two-level (multi-fidelity) model |
| `bo_active` | probability of improvement, expected improvement and upper confidence bound; the constrained expected improvement; the straddle score for locating a level set |
| `neural_mlp` | a network with one hidden layer of tanh units and closed-form derivatives with respect to its input up to the third; a least-squares fit of its output layer with the hidden layer fixed |
| `pinn` | collocation solvers for linear second-order boundary-value problems on Gaussian basis functions, with boundary conditions as weighted equations or built into the trial function; a search for the Thiele modulus from interior values |
| `sindy_ude` | sequentially thresholded least squares on a library of candidate terms, with derivatives or with running integrals; the steady state of a stirred tank with a supplied rate function, and its sensitivities by the implicit function theorem |
| `plotting` | the plotting style of the figures (Matplotlib) |
| `linear_physics`, `uncertainty` | of these, the capstone uses least squares with equality constraints, split conformal intervals and the Mahalanobis distance, and Lecture 13 uses the lasso; they are taught in Volumes I and II |
| `constants`, `foundations`, `descriptors`, `dim_reduction`, `clustering_phases`, `trees_ensembles` | methods of Volumes I and II, not used in this volume and included with their tests |

Run the tests with `pytest -q`. They include the 156 comparisons of the package with exact
identities, limits and reference values in `scripts/validate.py`, and checks that all 36 notebooks
are stored executed and free of errors.

## Repository layout

```
engml_3_frontier/                     the Python package
notebooks/part1_gaussian_processes/   Lectures 0-4, executed
notebooks/part2_bayesian_optimization/  Lectures 5-7
notebooks/part3_networks/             Lectures 8-9
notebooks/part4_collocation/          Lectures 10-12
notebooks/part5_rate_laws/            Lectures 13-15
notebooks/part6_capstone/             Lectures 16-17
solutions/                            worked solutions to the exercises, executed
tests/                                tests of the package and of the stored notebooks
docs/                                 introduction, syllabus, notation, validation report and references; images
scripts/                              the plain-text sources of the notebooks and the script that builds them;
                                      the validation report; the figures of this page
myst.yml                              Jupyter Book 2 configuration
```

The notebooks are built from plain-text sources: edit `scripts/lectures_*.py` or
`scripts/lecture_figures.py` and run `python scripts/build_notebooks.py`, which executes every
notebook in a fresh kernel. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Suggested references

The notebooks are self-contained and do not follow any book. For further study, see the list in
[docs/references.md](docs/references.md), which starts with C. E. Rasmussen and C. K. I. Williams,
*Gaussian Processes for Machine Learning* (MIT Press, 2006), which the authors make freely
available, and S. L. Brunton and J. N. Kutz, *Data-Driven Science and Engineering*, 2nd ed.
(Cambridge University Press, 2022).

## Companion books

- [engml-1-foundations](https://github.com/ktwyw/engml-1-foundations) and
  [engml-2-applied](https://github.com/ktwyw/engml-2-applied): Volumes I and II of this series.
- [engtransport](https://github.com/ktwyw/engtransport): heat and mass transfer through worked problems.
- [onsager-variational-methods](https://github.com/ktwyw/onsager-variational-methods): variational
  methods in soft matter.
- [error-analysis](https://github.com/ktwyw/error-analysis): evaluating, propagating and reporting
  uncertainty.
- [from-formulas-to-programs](https://github.com/ktwyw/from-formulas-to-programs): a first course in
  programming for engineers.

Also by the author: [engmath](https://github.com/ktwyw/engmath), [engstat](https://github.com/ktwyw/engstat),
[engnumeric](https://github.com/ktwyw/engnumeric), [engregress](https://github.com/ktwyw/engregress),
[engthermo](https://github.com/ktwyw/engthermo), [engbalance](https://github.com/ktwyw/engbalance),
[engreact](https://github.com/ktwyw/engreact), [engsep](https://github.com/ktwyw/engsep),
[fluidmech](https://github.com/ktwyw/fluidmech), [engrheo](https://github.com/ktwyw/engrheo),
[engcolloid](https://github.com/ktwyw/engcolloid), [polyphys](https://github.com/ktwyw/polyphys),
[engsim](https://github.com/ktwyw/engsim), [engmolines](https://github.com/ktwyw/engmolines),
[engstoch](https://github.com/ktwyw/engstoch), [englincontrol](https://github.com/ktwyw/englincontrol)
and [engdiscrete](https://github.com/ktwyw/engdiscrete).

## Scope and limitations

- **All data are synthetic.** Yield curves, viscosity and compressibility curves, concentration
  profiles, sensor values and rate data are generated in the notebooks from stated formulas and
  seeds with assumed constants. Names such as "yield", "catalyst" or "methanol" describe the form of
  an example and not a measurement, and no experiment or instrument is involved in the "closed loop"
  of the capstone.
- **Small problems.** The Gaussian processes have fixed hyperparameters chosen by hand or from a
  grid; there is no gradient-based optimization of the marginal likelihood. Most examples have one
  input, some two. The Gaussian process with derivative observations and the two-level model are in
  one dimension.
- **The "physics-informed networks" are linear.** The solvers of Lectures 10 to 12 and 16 fit the
  coefficients of fixed smooth basis functions by least squares, for linear equations in one
  dimension. Nonlinear equations, several dimensions and networks trained by gradient descent are
  outside the scope; so is the automatic differentiation of general programs (the derivatives of
  Lecture 8 are closed formulas for one architecture).
- **Lecture 2.** With 12 data points the marginal likelihood selects a length-scale near the best
  one, not the best one, and in Lecture 1 it does not identify the noise level.
- **Lecture 6.** In one dimension the straddle design and a design by variance locate a boundary
  almost equally well; the difference appears in two dimensions.
- **Lecture 7.** The constrained search proposes two infeasible runs out of six. It lowers the
  chance of such a run and is not a safety device.
- **Lecture 12.** The parameter is found on a grid, and one worked case hits the true value by
  chance; the figure with repeated noise shows the real scatter.
- **Lecture 14.** In the single runs of the demonstrations, regression on integrals succeeds at
  every noise level. Over 20 repetitions it fails in most runs at the two highest levels.
- **Lecture 15.** The hybrid model is accurate at residence times outside its data because the rate
  was trained over all concentrations the reactor can reach. It would not be accurate at
  concentrations outside that range.
- **Lecture 16.** The demonstration of a turning point uses an assumed, fixed slope of the rate.
- **Lecture 17.** The test surface is smooth with a single peak, and the first run chosen by the
  search is already at 99.4 % of the maximum; the comparison says little about harder surfaces.
  The offset removed by the carbon balance is the same in all channels, the most favourable case.
- **The solvers** are written to be read. They use dense linear algebra, and are meant for tens to
  hundreds of points, not as replacements for production libraries.

## Roadmap

Version 1.0.0 completes the series of three volumes.
[Volume I](https://github.com/ktwyw/engml-1-foundations) covers scientific Python, dimensional
analysis, corresponding states, molecular graph descriptors and regularized regression;
[Volume II](https://github.com/ktwyw/engml-2-applied) covers constrained and robust regression,
chemometrics, clustering, tree ensembles and conformal intervals. Planned for this volume:
optimization of hyperparameters by the gradient of the marginal likelihood, a nonlinear
boundary-value problem solved by iteration, repetitions over seeds for the comparisons that are now
single runs, and one example with measured data and a cited source. Corrections and suggestions are
welcome through the [issue tracker](https://github.com/ktwyw/engml-3-frontier/issues).

## Author

**Yanwei Wang**, Department of Chemical and Materials Engineering, School of Engineering, Nazarbayev
University, Astana, Kazakhstan · yanwei.wang@nu.edu.kz ·
ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833)

## Citing

Please cite the material using the metadata in [`CITATION.cff`](CITATION.cff).

## License

Code (`engml_3_frontier/`, `tests/`, `scripts/` and the code cells of the notebooks):
[MIT](LICENSE). Text, figures and notebook outputs: [CC BY 4.0](DATA_LICENSE.md).
