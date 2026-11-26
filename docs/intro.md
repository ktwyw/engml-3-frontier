# Machine learning and physics-informed modelling for chemical and materials engineers. Volume III: Gaussian processes, Bayesian optimization and physics-informed models

*Models that report their own uncertainty, choose the next experiment, and take a differential
equation or a balance as part of the model, with every method written out in NumPy and checked
against an exact result.*

Experiments in chemical and materials engineering are expensive, and the laws behind them are
partly known. This volume teaches methods that use both facts, in six parts. Gaussian processes
fit a few measurements and state how uncertain they are between them. Bayesian optimization uses
that uncertainty to decide where to measure next, for a maximum, for a boundary, in batches and
under constraints. A network with smooth units has derivatives in closed form, which is what is
needed to impose a differential equation on it. Physics-informed collocation solves
boundary-value problems, and inverse problems for their parameters, by least squares on smooth
basis functions. Rate laws are sought in concentration data by sparse regression, or learned as
the one unknown part of a reactor balance. A final part treats sensitivities of steady states and
a capstone that connects the methods in a closed loop on a synthetic surface.

Each lecture is an executed Jupyter notebook of about one hour. It states the principle and its
equations, works through four short demonstrations, and then repeats by hand the calculation of
the function of the package that it has used. The notebooks share a small Python package,
`engml_3_frontier`, written to be read as much as to be used; its core needs NumPy alone. Each
lecture has two numbered figures and ends with three exercises: one that verifies a result, one
that looks for a way in which the method fails, and one that asks the reader to write a function.
A worked solution to every exercise is given in the *Solutions* part of the book.

All data in this volume are synthetic: they are generated in the notebooks from stated formulas,
seeds and assumed constants, so that the answer is known and a method can be judged against it.
The "physics-informed networks" of Lectures 10 to 12 are linear least-squares problems on fixed
basis functions in one dimension; they show the idea and its accuracy, and not the training of a
deep network.

The level is that of the first year of graduate study. The lectures assume linear algebra,
least squares, ordinary differential equations, the reaction–diffusion problem of a catalyst
pellet, the balance of a stirred tank, and Python with NumPy.
[Volume I](https://github.com/ktwyw/engml-1-foundations) and
[Volume II](https://github.com/ktwyw/engml-2-applied) cover the regression and the constrained
least squares that the capstone uses. Symbols are collected in
[Notation and conventions](notation.md), a plan for a semester in the [syllabus](syllabus.md), the
checks of the package in the [validation report](validation.md), and books and articles for
further study in [Suggested references](references.md).

## Part I. Gaussian processes

| Lecture | Topics |
|---|---|
| [0. Gaussian process priors and stationary kernels](../notebooks/part1_gaussian_processes/00_stationary_kernels_bochner_and_function_priors.ipynb) | three stationary kernels; smoothness of the functions they describe; spectral densities and Bochner's theorem; length-scale and conditioning |
| [1. Gaussian process regression by Cholesky factorization](../notebooks/part1_gaussian_processes/01_cholesky_gaussian_process_regression_and_kriging.ipynb) | posterior mean and variance; the Cholesky factorization and two triangular solves; a viscosity curve over 5.5 decades; the noise term |
| [2. The marginal likelihood and automatic relevance determination](../notebooks/part1_gaussian_processes/02_gp_marginal_likelihood_and_hyperparameter_tuning.ipynb) | the data-fit and complexity terms of the marginal likelihood; choice of the length-scale; one length-scale per input |
| [3. Gaussian processes with derivative observations](../notebooks/part1_gaussian_processes/03_derivative_informed_gp_thermodynamic_slopes.ipynb) | covariances between values and slopes; the joint covariance matrix and the sign of its blocks; reconstruction from few values and several slopes |
| [4. Boundary conditions and multi-fidelity models](../notebooks/part1_gaussian_processes/04_physics_boundary_conditioned_and_multifidelity_gp.ipynb) | boundary conditions as derivative observations; the two-level model $f_H = \rho f_L + \delta$; how many expensive runs a cheap model replaces |

## Part II. Bayesian optimization and active learning

| Lecture | Topics |
|---|---|
| [5. Bayesian optimization: three acquisition functions](../notebooks/part2_bayesian_optimization/05_bayesian_optimization_expected_improvement_and_ucb.ipynb) | probability of improvement, expected improvement, upper confidence bound; a sequential search of eight runs; leaving a local maximum |
| [6. Locating a boundary: the straddle design](../notebooks/part2_bayesian_optimization/06_active_phase_boundary_and_level_set_discovery.ipynb) | locating where a response crosses a threshold; the straddle score; comparison with a variance design; a boundary in two dimensions |
| [7. Batches of experiments and constraints](../notebooks/part2_bayesian_optimization/07_batch_and_constrained_bayesian_optimization.ipynb) | batches by the Kriging-believer rule; expected improvement times probability of feasibility; counting infeasible runs |

## Part III. Differentiable networks and numerical derivatives

| Lecture | Topics |
|---|---|
| [8. A differentiable network and its exact derivatives](../notebooks/part3_networks/08_differentiable_tanh_mlps_and_exact_spatial_autodiff.ipynb) | a network with one hidden layer of tanh units; its first three derivatives with respect to the input; why ReLU units fail for second-order equations |
| [9. Finite differences, rounding error and networks with a fixed hidden layer](../notebooks/part3_networks/09_numerical_differentiation_tradeoffs_and_elms.ipynb) | truncation and rounding errors of finite differences; optimal steps; a network with a fixed hidden layer fitted by least squares; accuracy of its derivatives |

## Part IV. Physics-informed collocation

| Lecture | Topics |
|---|---|
| [10. Physics-informed collocation for boundary-value problems](../notebooks/part4_collocation/10_collocation_pinns_for_reaction_diffusion_bvps.ipynb) | a linear boundary-value problem as least squares on Gaussian basis functions; weighted boundary conditions; the width of the basis |
| [11. Boundary conditions built into the trial function](../notebooks/part4_collocation/11_hard_boundary_ansatze_and_stiff_pinn_diagnostics.ipynb) | a trial function that satisfies the boundary conditions for any coefficients; the effectiveness factor; comparison with weighted boundary conditions |
| [12. Inverse problems: a transport parameter from a few sensors](../notebooks/part4_collocation/12_inverse_pinns_parameter_estimation_from_sensors.ipynb) | a parameter of a differential equation from five interior values; elimination of the linear coefficients; noise; sensor positions without information |

## Part V. Rate laws from data and hybrid models

| Lecture | Topics |
|---|---|
| [13. Rate laws from data by sparse regression](../notebooks/part5_rate_laws/13_sparse_identification_of_reaction_kinetics_sindy.ipynb) | a library of candidate rate terms; sequentially thresholded least squares; comparison with the lasso; the threshold; collinear data |
| [14. Sparse regression on integrals for noisy data](../notebooks/part5_rate_laws/14_integral_and_weak_form_galerkin_sindy_under_noise.ipynb) | noise amplification by finite differences; regression on running integrals; the weak form with test functions |
| [15. Hybrid reactor models: an exact balance with a learned rate](../notebooks/part5_rate_laws/15_hybrid_grey_box_reactor_modelling_and_udes.ipynb) | an exact balance with a learned rate; a Gaussian process for the rate; bisection for the steady state; behaviour outside the data |

## Part VI. Sensitivities and a capstone

| Lecture | Topics |
|---|---|
| [16. Sensitivities by the implicit function theorem, and a parametric surrogate](../notebooks/part6_capstone/16_implicit_sensitivity_and_parametric_pde_operators.ipynb) | sensitivities of a steady state by the implicit function theorem; a turning point; a surrogate for the solution as a function of a parameter |
| [17. Capstone: a closed-loop search on a synthetic catalyst surface](../notebooks/part6_capstone/17_capstone_autonomous_self_driving_catalyst_lab.ipynb) | projection onto the carbon balance; a Gaussian process and the expected improvement over temperature and composition; a distance check; conformal intervals |

## Where to start

| If you are… | Read |
|---|---|
| fitting a response from few measurements | Lectures 0 to 2 |
| planning experiments | Lectures 1, 5, 6 and 7 |
| combining data with a differential equation | Lectures 8, 10, 11 and 12 |
| looking for a rate law in data | Lectures 13 to 15 |
| short of time | Lectures 1, 5, 10 and 13 |

## The three volumes

This is the third of three volumes. [Volume I](https://github.com/ktwyw/engml-1-foundations)
covers scientific Python, dimensional analysis, corresponding states, molecular graph descriptors
and regularized regression. [Volume II](https://github.com/ktwyw/engml-2-applied) covers
constrained and robust regression, chemometrics, clustering, tree ensembles and conformal
intervals. Each volume is a separate repository with its own package (`engml_1_foundations`,
`engml_2_applied`, `engml_3_frontier`).

## Companion books

- [engtransport](https://github.com/ktwyw/engtransport): heat and mass transfer through worked problems.
- [onsager-variational-methods](https://github.com/ktwyw/onsager-variational-methods): variational methods in soft matter.
- [error-analysis](https://github.com/ktwyw/error-analysis): evaluating, propagating and reporting uncertainty.
- [from-formulas-to-programs](https://github.com/ktwyw/from-formulas-to-programs): a first course in programming for engineers.

## Author and licence

Yanwei Wang, Department of Chemical and Materials Engineering, School of Engineering, Nazarbayev
University, Astana, Kazakhstan (yanwei.wang@nu.edu.kz, ORCID
[0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833)). The code is under the MIT licence;
the text, figures and notebook outputs are under CC BY 4.0. The source is at
[github.com/ktwyw/engml-3-frontier](https://github.com/ktwyw/engml-3-frontier).
