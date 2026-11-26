# Notation and conventions

## Conventions

- **Units.** Most examples are dimensionless: positions in a catalyst slab are divided by its
  half-thickness, concentrations by the surface concentration, and operating variables are scaled
  to an interval of order one. Where units appear, concentrations are in mol/L, times in s and
  temperatures in K.
- **Lectures** are numbered from 0 to 17. Equations are numbered within a lecture, (1.1), (1.2), …,
  and figures by lecture, Figure 6.1, Figure 6.2.
- **Vectors and matrices.** Bold lower-case letters are column vectors, bold capitals are matrices.
- **Indices in code** start at 0, as in Python.
- **Synthetic data** are generated in the notebooks with a fixed seed and are labelled as synthetic.
  Assumed parameters are labelled as assumed.
- **Names of methods.** "Run" means one evaluation of the synthetic function that stands for an
  experiment. "Collocation" means that a differential equation is imposed at a set of points on a
  trial function; the function names of the package keep the abbreviation `pinn`.

## Symbols

| Symbol | Meaning |
|---|---|
| $f(\mathbf{x}) \sim \mathcal{GP}(0, k)$ | a Gaussian process with zero mean and kernel $k$ |
| $k(\mathbf{x}, \mathbf{x}')$, $k(r)$ | kernel (covariance function); for a stationary kernel, a function of the separation $r$ |
| $\ell$, $\sigma_f$, $\sigma_n$ | length-scale, prior standard deviation and noise standard deviation |
| $S(\omega)$ | spectral density of a stationary kernel |
| $\mathbf{K}$, $\mathbf{K}_y = \mathbf{K} + \sigma_n^2\mathbf{I}$ | covariance matrix of the training points, without and with noise |
| $\mathbf{L}$ | Cholesky factor, $\mathbf{K}_y = \mathbf{L}\mathbf{L}^\top$ |
| $\boldsymbol{\alpha} = \mathbf{K}_y^{-1}\mathbf{y}$ | weights of the posterior mean |
| $\mu_*$, $\sigma_*$ | posterior mean and standard deviation at a new point |
| $k_{fd}$, $k_{dd}$ | covariance between a value and a slope, and between two slopes |
| $f_H$, $f_L$, $\rho$, $\delta$ | expensive response, cheap model, scale factor and discrepancy of the two-level model |
| $y_{\mathrm{best}}$ | best value observed so far |
| $\xi$ (Lectures 5 to 7) | margin in the probability of improvement and the expected improvement |
| $\Phi$, $\phi$ (Lectures 5 to 7) | distribution function and density of the standard normal distribution |
| PI, EI, UCB | probability of improvement, expected improvement, upper confidence bound |
| $\kappa$ (Lecture 5) | weight of the standard deviation in the upper confidence bound |
| $\tau$ (Lecture 6) | threshold whose level set is sought |
| $\beta$ (Lecture 6) | weight of the standard deviation in the straddle score |
| $c(\mathbf{x})$ | constraint, feasible where $c \le 0$ |
| $u_\theta(x)$ | a network or trial function with parameters $\theta$ |
| $w_j$, $b_j$, $v_j$ | input weight, bias and output weight of hidden unit $j$ |
| $h$, $\varepsilon_{\mathrm{mach}}$ | step of a finite difference; machine precision, $2.2\times 10^{-16}$ |
| $\phi$ (Lectures 4, 10 to 12, 16) | Thiele modulus, $L\sqrt{k_1/D_{\mathrm{eff}}}$ |
| $u(x)$ | concentration in a catalyst slab divided by its value at the surface; $x = 0$ is the centre |
| $\eta$ | effectiveness factor, $\tanh\phi/\phi$ for a slab with a first-order reaction |
| $D_{\mathrm{eff}}$ | effective diffusivity, here in units of $k_1L^2$ |
| $\boldsymbol{\Theta}(C)$, $\boldsymbol{\Xi}$ | library of candidate rate terms and their coefficients |
| $\lambda_{\mathrm{cut}}$ | threshold of sequentially thresholded least squares |
| $C$, $C_{\mathrm{in}}$, $C^*$ | concentration; feed concentration; steady-state concentration of a stirred tank |
| $\tau$ (Lectures 15, 16) | residence time |
| $r(C)$, $\hat r(C)$ | rate of reaction and its learned model |
| $D_M^2$ | squared Mahalanobis distance |
| $\hat q$ | half-width of a split conformal interval |
| RMSE | root-mean-square error |

Several letters have more than one meaning ($\phi$, $\tau$, $\kappa$, $\xi$); each lecture defines
its symbols where they first appear.
