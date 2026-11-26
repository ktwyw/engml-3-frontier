# Changelog

## 1.0.0 (2026-11-26)

First release. An open book of 18 executed lectures in six parts, each with four
demonstrations, two figures, three exercises and executed worked solutions, and the
`engml_3_frontier` package underneath.

### The book

- **Part I. Gaussian processes** (Lectures 0 to 4): stationary kernels and their spectral
  densities; regression by Cholesky factorization; the marginal likelihood and one
  length-scale per input; derivative observations; boundary conditions and two-level models.
- **Part II. Bayesian optimization and active learning** (Lectures 5 to 7): three acquisition
  functions; the straddle design for locating a boundary; batches and constraints.
- **Part III. Differentiable networks and numerical derivatives** (Lectures 8 and 9): a
  network with closed-form derivatives; truncation and rounding errors of finite differences;
  a network with a fixed hidden layer.
- **Part IV. Physics-informed collocation** (Lectures 10 to 12): boundary-value problems by
  least squares on smooth basis functions; boundary conditions built into the trial function;
  an inverse problem for the Thiele modulus.
- **Part V. Rate laws from data and hybrid models** (Lectures 13 to 15): sequentially
  thresholded least squares; regression on integrals and the weak form; a reactor balance
  with a learned rate.
- **Part VI. Sensitivities and a capstone** (Lectures 16 and 17): the implicit function
  theorem; a surrogate for a family of solutions; a closed-loop search on a synthetic surface.
- Every lecture compares the library with a calculation by hand and, where one exists, with an
  exact result. The statements in the text are those of the stored outputs.
- All data are synthetic and labelled so. Results that rest on a single run are identified, and
  three of them are repeated over realizations of the noise in the figures.
- A book site (Jupyter Book 2) with an introduction, a 14-week syllabus, notation, the
  validation report and suggested references.

### The package

- `engml_3_frontier` 1.0.0 (distribution name `engml-3-frontier`): `kernels_gp`, `bo_active`,
  `neural_mlp`, `pinn`, `sindy_ude` and `plotting` are taught in this volume; `linear_physics`
  and `uncertainty` are used by the capstone. The other modules of Volumes I and II are
  included with their tests; each volume has its own package (`engml_1_foundations`,
  `engml_2_applied`).
- 156 checks of the package against exact identities, limits and reference values
  (`scripts/validate.py`, reported in `docs/validation.md`), run by `pytest` together with
  checks that all 36 notebooks are stored executed and free of errors.
