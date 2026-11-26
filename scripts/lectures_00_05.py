"""Text and code of lectures 00 to 05, as plain data for scripts/build_notebooks.py."""

LECTURES_00_05 = [
    {
        "num": r'''00''',
        "slug": r'''00_stationary_kernels_bochner_and_function_priors''',
        "title": r'''0. Gaussian process priors and stationary kernels''',
        "hook": r'''A Gaussian process is a probability distribution over functions. Its covariance function, the kernel, states how strongly the values of the function at two points are related, and with that how smooth the function is assumed to be. This lecture compares three stationary kernels, the squared exponential and the Matérn kernels of order 3/2 and 5/2, in real space and through their spectral densities, which Bochner's theorem relates to the kernel by a Fourier transform. The choice matters when the data have a sharp feature, and for the conditioning of the matrices that the next lectures factorize.''',
        "objectives": [
            r'''State a Gaussian process prior and the meaning of its kernel.''',
            r'''Compare the squared-exponential, Matérn-5/2 and Matérn-3/2 kernels (`kernels_gp.rbf_kernel`, `kernels_gp.matern52_kernel`, `kernels_gp.matern32_kernel`) in real space and by the smoothness of the functions they describe.''',
            r'''Check Bochner's theorem by transforming the spectral densities (`kernels_gp.bochner_spectral_density_1d`) numerically back to the kernels.''',
            r'''Relate the length-scale to the mean-square slope of the prior and to the conditioning of the covariance matrix.''',
        ],
        "theory_md": r'''## 1. Principles and governing equations

A **Gaussian process (GP)** over an input domain $\mathcal{X} \subset \mathbb{R}^d$ (such as reduced temperature and pressure $\mathbf{x} = (T_r, P_r)^\top$) is a collection of random variables $\{f(\mathbf{x}) : \mathbf{x} \in \mathcal{X}\}$ any finite subset of which follows a joint multivariate Gaussian distribution. For a zero-mean prior, the entire geometry of the random field is encoded by the **covariance kernel** $k : \mathcal{X} \times \mathcal{X} \to \mathbb{R}$:

$$
\mathbb{E}[f(\mathbf{x})] = 0, \qquad \mathrm{Cov}\!\left(f(\mathbf{x}), f(\mathbf{x}')\right) = \mathbb{E}[f(\mathbf{x})\,f(\mathbf{x}')] = k(\mathbf{x}, \mathbf{x}') \tag{1.1}
$$

When the prior physics is translation-invariant and isotropic in normalized coordinates, $k(\mathbf{x}, \mathbf{x}') = k(r)$ depends only on the dimensionless Euclidean separation $r = \|\mathbf{x} - \mathbf{x}'\|_2$. The three foundational stationary kernels in scientific machine learning are parametrized by the signal variance $\sigma_f^2$ (units of $[f]^2$, e.g., $\mathrm{kJ^2\,mol^{-2}}$) and correlation length-scale $\ell$ (same units as $\mathbf{x}$):

$$
k_{\mathrm{RBF}}(r) = \sigma_f^2 \exp\!\left(-\frac{r^2}{2\ell^2}\right), \qquad
k_{3/2}(r) = \sigma_f^2 \left(1 + \frac{\sqrt{3}\,r}{\ell}\right)\exp\!\left(-\frac{\sqrt{3}\,r}{\ell}\right) \tag{1.2}
$$

$$
k_{5/2}(r) = \sigma_f^2 \left(1 + \frac{\sqrt{5}\,r}{\ell} + \frac{5r^2}{3\ell^2}\right)\exp\!\left(-\frac{\sqrt{5}\,r}{\ell}\right) \tag{1.3}
$$

By **Bochner's theorem (1933)**, a continuous stationary function $k(r)$ on $\mathbb{R}$ is positive semidefinite (i.e., $\mathbf{v}^\top \mathbf{K}\mathbf{v} \ge 0$ for all sample sets $\{\mathbf{x}_i\}_{i=1}^N$) if and only if it is the inverse Fourier transform of a non-negative **power spectral density** $S(\omega) \ge 0$:

$$
k(r) = \frac{1}{2\pi}\int_{-\infty}^{\infty} S(\omega)\,e^{i\omega r}\,\mathrm{d}\omega, \qquad
S(\omega) = \int_{-\infty}^{\infty} k(r)\,e^{-i\omega r}\,\mathrm{d}r \ge 0 \tag{1.4}
$$

Evaluating Eq. (1.4) for $\sigma_f^2 = 1$ gives the rate of decay at high wavenumber, which decides how many mean-square derivatives the process has:
- **RBF ($\nu \to \infty$):** $S_{\mathrm{RBF}}(\omega) = \sqrt{2\pi}\ell \exp(-\tfrac{1}{2}\ell^2\omega^2)$ (super-exponential decay $\implies C^\infty$ sample paths).
- **Matérn-5/2 ($\nu = 5/2$):** $S_{5/2}(\omega) = \frac{16\lambda^5}{3(\lambda^2 + \omega^2)^3}$ with $\lambda = \sqrt{5}/\ell$ ($\omega^{-6}$ algebraic tail $\implies C^2$ twice mean-square differentiable sample paths).
- **Matérn-3/2 ($\nu = 3/2$):** $S_{3/2}(\omega) = \frac{4\lambda^3}{(\lambda^2 + \omega^2)^2}$ with $\lambda = \sqrt{3}/\ell$ ($\omega^{-4}$ algebraic tail $\implies C^1$ once mean-square differentiable sample paths).''',
        "demo1_code": r'''heading("Demonstration 1: Real-Space Stationary Kernels & Bochner Spectral Densities")
r_pts = np.array([0.0, 0.25, 0.50, 1.00, 1.50, 2.50])
ell_0, sf_0 = 1.10, 1.00

k_rbf = kernels_gp.rbf_kernel(r_pts[:, None], np.array([[0.0]]), length_scale=ell_0, sigma_f=sf_0).ravel()
k_m52 = kernels_gp.matern52_kernel(r_pts[:, None], np.array([[0.0]]), length_scale=ell_0, sigma_f=sf_0).ravel()
k_m32 = kernels_gp.matern32_kernel(r_pts[:, None], np.array([[0.0]]), length_scale=ell_0, sigma_f=sf_0).ravel()

print(f"{'Separation r':>12s} | {'k_RBF(r)':>11s} | {'k_Matern52(r)':>13s} | {'k_Matern32(r)':>13s} | {'S_52(w=r)/S_52(0)':>18s}")
print("-" * 78)
s52_0 = float(kernels_gp.bochner_spectral_density_1d(np.array([0.0]), length_scale=ell_0, kernel="matern52")[0])
for rv, kr, k5, k3 in zip(r_pts, k_rbf, k_m52, k_m32):
    sw = float(kernels_gp.bochner_spectral_density_1d(np.array([rv]), length_scale=ell_0, kernel="matern52")[0])
    print(f"{rv:12.2f} | {kr:11.6f} | {k5:13.6f} | {k3:13.6f} | {sw / s52_0:18.6f}")

assert np.allclose([k_rbf[0], k_m52[0], k_m32[0]], [1.0, 1.0, 1.0], atol=1e-15)
assert np.all(np.diff(k_m52) < 0.0), "Isotropic covariance must decay strictly with distance r."
''',
        "post1_md": r'''**What Demonstration 1 shows.** All three kernels equal $\sigma_f^2 = 1$ at $r = 0$. At $r = 0.25$ the RBF kernel has fallen to $0.975$, the Matérn-5/2 kernel to $0.959$ and the Matérn-3/2 kernel to $0.940$: the rougher the kernel, the faster the correlation falls at short distances. In the tail the order is reversed ($0.076$, $0.091$ and $0.096$ at $r = 2.5$). Functions drawn from the three priors are infinitely differentiable, twice differentiable and once differentiable, respectively. The last column is the spectral density of the Matérn-5/2 kernel relative to its value at zero frequency.

---

## 2. Numerical walkthrough

Let us now construct the $N \times N$ Gram covariance matrix $\mathbf{K} \in \mathbb{R}^{N\times N}$ over a grid of process states, compute its eigenvalue spectrum $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_N > 0$, and verify Bochner's integral transform (Eq. 1.4) by direct numerical quadrature on a fine lag grid $r \in [-12, 12]$. Notice how the eigenvalue decay of the Gram matrix $\mathbf{K}$ mirrors the continuous Fourier spectral density $S(\omega)$: the RBF Gram matrix becomes numerically rank-deficient ($\lambda_{\min}(\mathbf{K}) \sim 10^{-16}$) much faster than Matérn-5/2 or Matérn-3/2.''',
        "demo2_code": r'''heading("Demonstration 2: Bochner Quadrature Verification & Gram Matrix Eigenvalue Decay")
r_grid = np.linspace(-12.0, 12.0, 4001)
dr = float(r_grid[1] - r_grid[0])
omega_test = np.array([0.0, 0.5, 1.0, 2.0, 3.5])

for k_name, k_fn in [
    ("rbf", kernels_gp.rbf_kernel),
    ("matern32", kernels_gp.matern32_kernel),
    ("matern52", kernels_gp.matern52_kernel),
]:
    k_vals = k_fn(r_grid[:, None], np.array([[0.0]]), length_scale=ell_0, sigma_f=1.0).ravel()
    S_num = np.array([np.sum(k_vals * np.cos(w * r_grid)) * dr for w in omega_test])
    S_exact = kernels_gp.bochner_spectral_density_1d(omega_test, length_scale=ell_0, kernel=k_name)
    rel_err = float(np.max(np.abs(S_num - S_exact) / S_exact))
    X_nodes = np.linspace(0.0, 2.0, 18)[:, None]
    eig_min = float(np.min(np.linalg.eigvalsh(k_fn(X_nodes, X_nodes, length_scale=ell_0, sigma_f=1.0))))
    print(f"Kernel {k_name:8s} | Max Bochner quadrature rel. error = {rel_err:.3e} | Gram lambda_min(N=18) = {eig_min:.3e}")
    assert rel_err < 1e-3

# Verify Parseval total variance identity: (1 / 2pi) * int S(omega) d_omega == k(0) == 1.0
w_int = np.linspace(-45.0, 45.0, 9001)
dw = float(w_int[1] - w_int[0])
var_m52 = float(np.sum(kernels_gp.bochner_spectral_density_1d(w_int, length_scale=ell_0, kernel="matern52")) * dw / (2.0 * np.pi))
print(f"\nParseval total variance integral (Matern-5/2): {var_m52:.6f} (exact k(0) = 1.000000)")
assert abs(var_m52 - 1.0) < 5e-4
''',
        "post2_md": r'''**What Demonstration 2 shows.** The inverse Fourier transform of each spectral density, computed by quadrature, reproduces the kernel to a relative error of $4\times 10^{-14}$ (RBF), $6\times 10^{-7}$ (Matérn-3/2) and $4\times 10^{-8}$ (Matérn-5/2), and the integral of the Matérn-5/2 density equals $k(0) = 1$. The smallest eigenvalue of the Gram matrix of $18$ points is $-1.3\times 10^{-16}$ for the RBF kernel, which is zero to rounding error, so the matrix is numerically singular. For the two Matérn kernels it is $5.4\times 10^{-4}$ and $9.2\times 10^{-6}$. This is the practical reason for a small noise term on the diagonal, and one reason why Matérn kernels are often preferred for interpolating noise-free data.

---

## 3. Worked case study

The data are eight values of a synthetic compressibility-factor curve $Z(P_r)$ on $P_r \in [0.2, 4]$ whose slope changes sharply near $P_r = 1.15$; the form of the curve is assumed and does not represent a particular fluid. Two Gaussian processes with the same length-scale are fitted to them, one with the squared-exponential kernel and one with the Matérn-5/2 kernel.''',
        "demo3_code": r'''heading("Demonstration 3: A Synthetic Compressibility Curve with a Knee — RBF vs. Matern-5/2")
def true_supercritical_Z(Pr: np.ndarray) -> np.ndarray:
    # a synthetic compressibility-factor curve with a sharp change of slope near P_r = 1.15 (assumed form)
    return 1.0 - 0.52 * Pr * np.exp(-0.65 * (Pr ** 1.6)) + 0.08 * np.tanh(3.2 * (Pr - 1.15))

Pr_obs = np.array([0.2, 0.7, 1.05, 1.25, 1.6, 2.2, 3.0, 4.0])
Z_obs = true_supercritical_Z(Pr_obs)
Pr_dense = np.linspace(0.2, 4.0, 120)
Z_true = true_supercritical_Z(Pr_dense)

gp_rbf = kernels_gp.GaussianProcessRegressor(length_scale=0.85, sigma_f=1.0, sigma_n=1e-5, kernel="rbf").fit(Pr_obs, Z_obs)
gp_m52 = kernels_gp.GaussianProcessRegressor(length_scale=0.85, sigma_f=1.0, sigma_n=1e-5, kernel="matern52").fit(Pr_obs, Z_obs)

mu_rbf, _ = gp_rbf.predict(Pr_dense)
mu_m52, _ = gp_m52.predict(Pr_dense)

rmse_rbf = float(np.sqrt(np.mean((mu_rbf - Z_true) ** 2)))
rmse_m52 = float(np.sqrt(np.mean((mu_m52 - Z_true) ** 2)))
max_rbf = float(np.max(np.abs(mu_rbf - Z_true)))
max_m52 = float(np.max(np.abs(mu_m52 - Z_true)))

print(f"RBF (C^inf)      : RMSE = {rmse_rbf:.5f} | Max abs error = {max_rbf:.5f}")
print(f"Matern-5/2 (C^2) : RMSE = {rmse_m52:.5f} | Max abs error = {max_m52:.5f}")
assert rmse_m52 < rmse_rbf and max_m52 < max_rbf
''',
        "post3_md": r'''**What Demonstration 3 shows.** The data are eight points of a synthetic compressibility-factor curve with a sharp change of slope near $P_r = 1.15$, and both models use the same length-scale, $\ell = 0.85$. The RBF model has an RMSE of $0.0355$ and a largest error of $0.090$; the Matérn-5/2 model has $0.0166$ and $0.044$, about half. The RBF prior assumes a function that is smooth to all orders, and the curve is not. This is one example with one length-scale, not a general ranking of the two kernels.

---

## 4. What if: sensitivity to the parameters

What happens as we vary the correlation length-scale $\ell \in \{0.25, 0.50, 1.00, 2.00, 4.00\}$? By differentiating Eq. (1.4) twice with respect to $r$ at $r = 0$, the expected mean-square slope $\mathbb{E}[|f'(x)|^2] = -k''(0)$ of a stationary GP sample path is determined by the second spectral moment:

$$
\mathbb{E}\!\left[\left(\frac{\mathrm{d}f}{\mathrm{d}x}\right)^2\right] = -k''(0) = \frac{1}{2\pi}\int_{-\infty}^{\infty} \omega^2 S(\omega)\,\mathrm{d}\omega = \begin{cases} \dfrac{\sigma_f^2}{\ell^2} & \text{(RBF)} \\[8pt] \dfrac{5\sigma_f^2}{3\ell^2} & \text{(Matérn-5/2)} \\[8pt] \dfrac{3\sigma_f^2}{\ell^2} & \text{(Matérn-3/2)} \end{cases} \tag{1.5}
$$

Let us sweep $\ell$ and verify that the RMS prior slope scales inversely with $\ell$ ($\propto \ell^{-1}$) while the Gram matrix condition number $\kappa(\mathbf{K}_y)$ grows rapidly with $\ell$.''',
        "demo4_code": r'''heading("Demonstration 4: Length-Scale Sensitivity Sweep — Prior Slope & Conditioning")
ell_sweep = [0.25, 0.50, 1.00, 2.00, 4.00]
X_ten = np.linspace(0.0, 2.0, 10)[:, None]
print("   ell |   -k_RBF''(0) |   -k_M52''(0) |   S_M52(w=0) |   cond(K_M52 + 1e-8 I)")
print("-" * 76)
conds = []
for lv in ell_sweep:
    d2_rbf = 1.0 / (lv ** 2)
    d2_m52 = 5.0 / (3.0 * (lv ** 2))
    s0 = float(kernels_gp.bochner_spectral_density_1d(np.array([0.0]), length_scale=lv, kernel="matern52")[0])
    K_mat = kernels_gp.matern52_kernel(X_ten, X_ten, length_scale=lv, sigma_f=1.0) + 1e-8 * np.eye(10)
    c_num = float(np.linalg.cond(K_mat))
    conds.append(c_num)
    print(f"{lv:6.2f} | {d2_rbf:13.4f} | {d2_m52:13.4f} | {s0:12.4f} | {c_num:22.3e}")

assert conds[-1] > 1e4 * conds[0], "Larger length-scales increase inter-node correlation and condition number."
''',
        "post4_md": r'''**What Demonstration 4 shows.** As $\ell$ increases from $0.25$ to $4$, the mean-square slope of the prior, $-k''(0)$, falls by a factor of $256$ (it is $1/\ell^2$ for the RBF kernel and $5/(3\ell^2)$ for the Matérn-5/2 kernel), and the condition number of the Matérn-5/2 Gram matrix with a diagonal term of $10^{-8}$ rises from $18$ to $2\times 10^{7}$, because neighbouring rows become nearly equal.

---

## Inside the algorithm

Below we inspect `engml_3_frontier.kernels_gp.matern52_kernel` and `engml_3_frontier.kernels_gp.bochner_spectral_density_1d` and verify a pure-NumPy implementation against the library implementation to machine precision ($< 10^{-12}$).''',
        "inside_code": r'''heading("Inside the Algorithm: Pure-NumPy Stationary Kernels & Bochner Spectra vs. the Library")
X_a = np.array([[-1.2], [0.0], [0.8], [2.1]])
X_b = np.array([[-0.5], [0.4], [1.7]])
ell_chk, sf_chk = 1.35, 1.20

# By hand (pure NumPy): Matern-5/2 covariance matrix and 1-D Bochner spectral density
dist_ab = np.sqrt(np.sum((X_a[:, None, :] - X_b[None, :, :]) ** 2, axis=-1))
s_ab = np.sqrt(5.0) * dist_ab / ell_chk
K_m52_hand = (sf_chk ** 2) * (1.0 + s_ab + (s_ab ** 2) / 3.0) * np.exp(-s_ab)

w_chk = np.array([0.0, 0.75, 1.50, 3.00])
lam_52 = np.sqrt(5.0) / ell_chk
S_m52_hand = (16.0 * (lam_52 ** 5) / 3.0) / ((lam_52 ** 2 + w_chk ** 2) ** 3)

# Library:
K_m52_lib = kernels_gp.matern52_kernel(X_a, X_b, length_scale=ell_chk, sigma_f=sf_chk)
S_m52_lib = kernels_gp.bochner_spectral_density_1d(w_chk, length_scale=ell_chk, kernel="matern52")

diff_K = float(np.max(np.abs(K_m52_hand - K_m52_lib)))
diff_S = float(np.max(np.abs(S_m52_hand - S_m52_lib)))
print(f"by hand (pure NumPy) K_m52[0,:]: {np.round(K_m52_hand[0], 8)}")
print(f"library               K_m52[0,:]: {np.round(K_m52_lib[0], 8)}")
print(f"Max |K_hand - K_lib| = {diff_K:.3e} | Max |S_hand - S_lib| = {diff_S:.3e}")
assert diff_K < 1e-12 and diff_S < 1e-12
''',
        "ex1_prompt": r'''Verify the origin curvature identity $k''(0) = -\frac{1}{2\pi}\int_{-\infty}^{\infty} \omega^2 S(\omega)\,\mathrm{d}\omega$ for the Matérn-5/2 kernel ($k''(0) = -\frac{5}{3\ell^2}\sigma_f^2$) and the RBF kernel ($k''(0) = -\frac{1}{\ell^2}\sigma_f^2$) at $\ell = 1.25,\, \sigma_f = 1.0$ by numerical quadrature over $\omega \in [-50, 50]$ to within $0.5\%$ relative error.''',
        "ex2_prompt": r'''Demonstrate why a naive non-Bochner 'tent/boxcar-violating' pseudo-kernel $k_{\mathrm{bad}}(r) = \cos(2r)$ or truncated polynomial $k_{\mathrm{trunc}}(r) = \max(0, 1 - r^2)$ in $d=3$ dimensions can violate positive-definiteness or why the fourth spectral moment $\int \omega^4 S_{3/2}(\omega)\,\mathrm{d}\omega$ of the Matérn-3/2 kernel diverges as the cutoff frequency $\Omega_{\max}$ grows from $10$ to $200$, proving that Matérn-3/2 sample paths are NOT twice mean-square differentiable.''',
        "ex3_prompt": r'''Implement from scratch a function `my_rational_quadratic_kernel(X1, X2, length_scale=1.0, alpha=2.0, sigma_f=1.0)` evaluating the rational quadratic scale-mixture kernel $k_{\mathrm{RQ}}(r) = \sigma_f^2 \left(1 + \frac{r^2}{2\alpha\ell^2}\right)^{-\alpha}$, and verify that as the scale-mixture parameter $\alpha \to \infty$ ($\alpha = 500$), $k_{\mathrm{RQ}}(r)$ converges to `kernels_gp.rbf_kernel` across `X_a, X_b` within $2 \times 10^{-3}$.''',
        "ex1_code": r'''ell_ex1 = 1.25
w_grid1 = np.linspace(-50.0, 50.0, 20001)
dw1 = float(w_grid1[1] - w_grid1[0])

S_rbf1 = kernels_gp.bochner_spectral_density_1d(w_grid1, length_scale=ell_ex1, kernel="rbf")
S_m521 = kernels_gp.bochner_spectral_density_1d(w_grid1, length_scale=ell_ex1, kernel="matern52")

d2k0_rbf_num = -float(np.sum((w_grid1 ** 2) * S_rbf1) * dw1 / (2.0 * np.pi))
d2k0_m52_num = -float(np.sum((w_grid1 ** 2) * S_m521) * dw1 / (2.0 * np.pi))

d2k0_rbf_exact = -1.0 / (ell_ex1 ** 2)
d2k0_m52_exact = -5.0 / (3.0 * (ell_ex1 ** 2))
print(f"RBF       k''(0): spectral integral = {d2k0_rbf_num:.6f} | exact = {d2k0_rbf_exact:.6f}")
print(f"Matern5/2 k''(0): spectral integral = {d2k0_m52_num:.6f} | exact = {d2k0_m52_exact:.6f}")
assert np.isclose(d2k0_rbf_num, d2k0_rbf_exact, rtol=1e-3)
assert np.isclose(d2k0_m52_num, d2k0_m52_exact, rtol=5e-3)
''',
        "ex2_code": r'''Omega_caps = [10.0, 25.0, 50.0, 100.0, 400.0]
m4_m32, m4_m52 = [], []
for W_max in Omega_caps:
    wg = np.linspace(-W_max, W_max, 50001)
    dwg = float(wg[1] - wg[0])
    s32 = kernels_gp.bochner_spectral_density_1d(wg, length_scale=1.0, kernel="matern32")
    s52 = kernels_gp.bochner_spectral_density_1d(wg, length_scale=1.0, kernel="matern52")
    m4_m32.append(float(np.sum((wg ** 4) * s32) * dwg / (2.0 * np.pi)))
    m4_m52.append(float(np.sum((wg ** 4) * s52) * dwg / (2.0 * np.pi)))
    print(f"Cutoff Omega = {W_max:5.1f} | 4th moment Matern-3/2 = {m4_m32[-1]:10.3f} (diverges ~ Omega) | Matern-5/2 = {m4_m52[-1]:8.4f} (converges to 25/ell^4 = 25.0000)")

assert m4_m32[-1] > 15.0 * m4_m32[0], "Matern-3/2 fourth spectral moment must diverge linearly with cutoff Omega."
assert abs(m4_m52[-1] - 25.0) < 0.30, "Matern-5/2 fourth spectral moment must converge to 25/ell^4 = 25.0."
''',
        "ex3_code": r'''def my_rational_quadratic_kernel(
    X1: np.ndarray, X2: np.ndarray, length_scale: float = 1.0, alpha: float = 2.0, sigma_f: float = 1.0
) -> np.ndarray:
    A = np.atleast_2d(np.asarray(X1, dtype=float))
    B = np.atleast_2d(np.asarray(X2, dtype=float))
    sq_dist = np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=-1)
    return (sigma_f ** 2) * ((1.0 + sq_dist / (2.0 * alpha * (length_scale ** 2))) ** (-alpha))

K_rq_2 = my_rational_quadratic_kernel(X_a, X_b, length_scale=1.2, alpha=2.0, sigma_f=1.0)
K_rq_500 = my_rational_quadratic_kernel(X_a, X_b, length_scale=1.2, alpha=500.0, sigma_f=1.0)
K_rbf_ref = kernels_gp.rbf_kernel(X_a, X_b, length_scale=1.2, sigma_f=1.0)
err_rq_limit = float(np.max(np.abs(K_rq_500 - K_rbf_ref)))
print(f"Rational Quadratic (alpha=500) vs RBF max difference: {err_rq_limit:.3e}")
assert err_rq_limit < 2e-3 and np.all(np.diag(my_rational_quadratic_kernel(X_a, X_a, 1.2, 2.0, 1.0)) == 1.0)
''',
        "ex1_exp": r'''Differentiating Bochner's inverse Fourier representation $k(r) = \frac{1}{2\pi}\int S(\omega)e^{i\omega r}\,\mathrm{d}\omega$ twice under the integral sign yields $k''(0) = -\frac{1}{2\pi}\int \omega^2 S(\omega)\,\mathrm{d}\omega$. Because both $S_{\mathrm{RBF}}(\omega)$ and $S_{5/2}(\omega) \propto \omega^{-6}$ decay faster than $\omega^{-3}$, their second spectral moments converge to $-1/\ell^2$ and $-5/(3\ell^2)$, confirming continuous first derivatives in mean square.''',
        "ex2_exp": r'''For a stationary Gaussian process to possess a mean-square second derivative $f''(x)$, the fourth spectral moment $\mathbb{E}[|f''(x)|^2] = k^{(4)}(0) = \frac{1}{2\pi}\int \omega^4 S(\omega)\,\mathrm{d}\omega$ must be finite. Because $S_{3/2}(\omega) \propto \omega^{-4}$, multiplying by $\omega^4$ leaves a constant asymptote whose integral diverges linearly with $\Omega_{\max}$. By contrast, $S_{5/2}(\omega) \propto \omega^{-6}$ gives an integrable $\omega^{-2}$ integrand converging to $k_{5/2}^{(4)}(0) = \lambda^4\sigma_f^2 = \frac{25}{\ell^4}\sigma_f^2 = 25.0$.''',
        "ex3_takeaway": r'''**Discussion.** The rational quadratic kernel corresponds to a Gamma scale mixture of squared-exponential kernels with different length-scales. By the fundamental limit $\lim_{\alpha\to\infty}(1 + z/\alpha)^{-\alpha} = e^{-z}$ with $z = r^2/(2\ell^2)$, `my_rational_quadratic_kernel` approaches `rbf_kernel` monotonically as $\alpha \to \infty$.''',
    },
    {
        "num": r'''01''',
        "slug": r'''01_cholesky_gaussian_process_regression_and_kriging''',
        "title": r'''1. Gaussian process regression by Cholesky factorization''',
        "hook": r'''Conditioning a Gaussian process on data gives a prediction and a standard deviation at every point. The prediction interpolates the data, the standard deviation is small near the data and returns to its prior value far from them. Both follow from one Cholesky factorization of the covariance matrix of the data. The lecture works through the factorization, applies it to a viscosity curve over five decades of shear rate, and examines the role of the noise term on the diagonal.''',
        "objectives": [
            r'''Derive the posterior mean and variance of a Gaussian process conditioned on data.''',
            r'''Compute them from one Cholesky factorization and two triangular solves (`kernels_gp.GaussianProcessRegressor`).''',
            r'''Interpolate a Carreau viscosity curve with assumed parameters and read the predictive standard deviation between the data.''',
            r'''Examine the role of the noise term on the diagonal for noisy data and for nearly repeated points.''',
        ],
        "theory_md": r'''## 1. Principles and governing equations

Suppose we observe $N$ noisy experimental measurements $y_i = f(\mathbf{x}_i) + \varepsilon_i$ where the independent Gaussian measurement noise has variance $\mathrm{Var}(\varepsilon_i) = \sigma_n^2$. Under a Gaussian process prior $f \sim \mathcal{GP}(0, k(\mathbf{x}, \mathbf{x}'))$, the joint distribution of the observed vector $\mathbf{y} \in \mathbb{R}^N$ and the latent function value $f_* = f(\mathbf{x}_*)$ at any query state $\mathbf{x}_*$ is:

$$
\begin{pmatrix} \mathbf{y} \\ f_* \end{pmatrix} \sim \mathcal{N}\!\left(
\begin{pmatrix} \mathbf{0} \\ 0 \end{pmatrix},
\begin{pmatrix} \mathbf{K} + \sigma_n^2\mathbf{I}_N & \mathbf{k}_* \\ \mathbf{k}_*^\top & k(\mathbf{x}_*, \mathbf{x}_*) \end{pmatrix}
\right) \tag{1.1}
$$

where $K_{ij} = k(\mathbf{x}_i, \mathbf{x}_j)$ is the $N\times N$ training Gram matrix and $(\mathbf{k}_*)_i = k(\mathbf{x}_i, \mathbf{x}_*)$ is the $N\times 1$ cross-covariance vector. By the standard Schur-complement conditioning formula for multivariate Gaussians, the posterior predictive distribution $f_* \mid \mathbf{X}, \mathbf{y}, \mathbf{x}_* \sim \mathcal{N}(\mu_*(\mathbf{x}_*), \sigma_*^2(\mathbf{x}_*))$ has closed-form mean and variance:

$$
\mu_*(\mathbf{x}_*) = \mathbf{k}_*^\top (\mathbf{K} + \sigma_n^2\mathbf{I}_N)^{-1}\mathbf{y} = \mathbf{k}_*^\top \boldsymbol{\alpha} \tag{1.2}
$$

$$
\sigma_*^2(\mathbf{x}_*) = k(\mathbf{x}_*, \mathbf{x}_*) - \mathbf{k}_*^\top (\mathbf{K} + \sigma_n^2\mathbf{I}_N)^{-1}\mathbf{k}_* = k(\mathbf{x}_*, \mathbf{x}_*) - \|\mathbf{v}_*\|_2^2 \tag{1.3}
$$

Forming the inverse with `np.linalg.inv(K_y)` is less accurate and slower than a **Cholesky decomposition**:

$$
\mathbf{K}_y = \mathbf{K} + \sigma_n^2\mathbf{I}_N = \mathbf{L}\mathbf{L}^\top, \qquad
\boldsymbol{\alpha} = \mathbf{L}^{-\top}(\mathbf{L}^{-1}\mathbf{y}), \qquad
\mathbf{v}_* = \mathbf{L}^{-1}\mathbf{k}_* \tag{1.4}
$$

where $\mathbf{L} \in \mathbb{R}^{N\times N}$ is lower triangular with strictly positive diagonal entries $L_{ii} > 0$. Notice from Eq. (1.3) that the variance reduction $\|\mathbf{v}_*\|_2^2 \ge 0$ is a sum of squares, guaranteeing $0 \le \sigma_*^2(\mathbf{x}_*) \le \sigma_f^2$ everywhere.''',
        "demo1_code": r'''heading("Demonstration 1: Exact Interpolation, Zero Node Uncertainty & Far-Field Prior Reversion")
x_tr_1 = np.array([0.0, 0.8, 1.6, 2.4, 3.2])
y_tr_1 = np.sin(x_tr_1) + 0.25 * np.cos(2.0 * x_tr_1)
gp_1 = kernels_gp.GaussianProcessRegressor(length_scale=0.95, sigma_f=1.25, sigma_n=1e-6, kernel="matern52").fit(x_tr_1, y_tr_1)

x_probe = np.array([0.0, 0.4, 0.8, 1.2, 1.6, 10.0, 50.0])
mu_p, std_p = gp_1.predict(x_probe)

print(f"{'x_probe':>8s} | {'Regime':>18s} | {'Posterior Mean':>14s} | {'Posterior Std':>13s} | {'Variance Reduction':>18s}")
print("-" * 82)
for xp, mp, sp in zip(x_probe, mu_p, std_p):
    is_node = any(abs(xp - xt) < 1e-12 for xt in x_tr_1)
    regime = "Training Node" if is_node else ("Far-Field Limit" if xp >= 10.0 else "Interior Gap")
    var_red = (gp_1.sigma_f ** 2) - (sp ** 2)
    print(f"{xp:8.2f} | {regime:>18s} | {mp:14.6f} | {sp:13.6f} | {var_red:18.6f}")

mu_nodes, std_nodes = gp_1.predict(x_tr_1)
assert np.max(np.abs(mu_nodes - y_tr_1)) < 1e-4
assert np.max(std_nodes) < 1e-3
assert np.isclose(std_p[-1], gp_1.sigma_f, rtol=1e-6)
''',
        "post1_md": r'''**What Demonstration 1 shows.** At the three training points the posterior mean equals the data and the posterior standard deviation is $10^{-6}$, the assumed noise. In the gaps between them ($x = 0.4$ and $1.2$) the standard deviation is $0.28$ and $0.26$. Far from the data ($x = 10$ and $50$) the mean returns to the prior mean, zero, and the standard deviation to the prior value $\sigma_f = 1.25$. The last column is the amount by which the data reduce the prior variance, $\|\mathbf{v}_*\|^2$: all of $\sigma_f^2 = 1.5625$ at a training point, and nothing far away.

---

## 2. Numerical walkthrough

Let us inspect the intermediate triangular factor $\mathbf{L}$, dual weight vector $\boldsymbol{\alpha} = \mathbf{K}_y^{-1}\mathbf{y}$, and variance-reduction vector $\mathbf{v}_* = \mathbf{L}^{-1}\mathbf{k}_*$ on a 4-point rheometer dataset. Notice how $\boldsymbol{\alpha}$ stores the global linear combination weights: once $\mathbf{L}$ and $\boldsymbol{\alpha}$ are cached during `.fit(X, y)` in $\mathcal{O}(N^3/3)$ operations, evaluating the posterior mean at any new query state requires only a single inner product $\mathbf{k}_*^\top \boldsymbol{\alpha}$ ($\mathcal{O}(N)$ operations).''',
        "demo2_code": r'''heading("Demonstration 2: Inspecting Cholesky Factor L, Dual Weights alpha & v = L^(-1) k_*")
x_four = np.array([0.0, 1.0, 2.0, 3.0])
y_four = np.array([1.0, 0.4, -0.5, -0.8])
gp_4 = kernels_gp.GaussianProcessRegressor(length_scale=1.1, sigma_f=1.0, sigma_n=1e-4, kernel="matern52").fit(x_four, y_four)

print("Lower-triangular Cholesky factor L (shape 4x4):")
print(np.round(gp_4.L_, 5))
print("\nDual weight vector alpha = K_y^(-1) y:", np.round(gp_4.alpha_, 5))

# Reconstruct K_y from L @ L.T and verify K_y @ alpha == y_four:
K_y_recon = gp_4.L_ @ gp_4.L_.T
residual_alpha = float(np.max(np.abs(K_y_recon @ gp_4.alpha_ - y_four)))
print(f"Max linear system residual ||(L L^T) alpha - y||_inf = {residual_alpha:.3e}")
assert residual_alpha < 1e-12
assert np.allclose(np.triu(gp_4.L_, k=1), 0.0, atol=1e-15), "Cholesky factor L must be lower triangular."
''',
        "post2_md": r'''**What Demonstration 2 shows.** The Cholesky factor $\mathbf{L}$ is lower triangular, so $\mathbf{K}_y\boldsymbol{\alpha} = \mathbf{y}$ is solved by one forward and one backward substitution, without forming the inverse of $\mathbf{K}_y$. The residual of the solution is $2\times 10^{-16}$.

---

## 3. Worked case study

In polymer processing (extrusion, injection molding, and fiber spinning), the shear-rate-dependent apparent viscosity $\eta(\dot{\gamma})$ of a polymer melt follows the **Carreau–Yasuda constitutive equation**:

$$
\eta(\dot{\gamma}) = \eta_\infty + (\eta_0 - \eta_\infty)\left[1 + (\lambda\dot{\gamma})^a\right]^{\frac{n - 1}{a}} \tag{1.5}
$$

where $\eta_0 = 120\;\mathrm{Pa\cdot s}$ is the zero-shear Newtonian plateau viscosity, $\eta_\infty = 0.05\;\mathrm{Pa\cdot s}$ is the infinite-shear limit, $\lambda = 0.8\;\mathrm{s}$ is the longest reptation relaxation time, $n = 0.35$ is the power-law index, and $a = 2$. Let us train a Matérn-5/2 Cholesky GP on 9 sparse rheometer measurements across $\log_{10}(\dot{\gamma}/\mathrm{s^{-1}}) \in [-2.0, 3.5]$ (with a deliberately wide measurement gap between $\log_{10}\dot{\gamma} = 0.5$ and $1.5$) and compare it against cubic polynomial regression.''',
        "demo3_code": r'''heading("Demonstration 3: A Carreau Viscosity Curve (Assumed Parameters) Across 5.5 Decades of Shear Rate")
log_gd_train = np.array([-2.0, -1.2, -0.5, 0.0, 0.5, 1.5, 2.2, 2.8, 3.5])

def carreau_log_eta(lg: np.ndarray) -> np.ndarray:
    gd = 10.0 ** lg
    eta = 0.05 + (120.0 - 0.05) * ((1.0 + (0.8 * gd) ** 2) ** ((0.35 - 1.0) / 2.0))
    return np.log10(eta)

y_train_cy = carreau_log_eta(log_gd_train)
gp_cy = kernels_gp.GaussianProcessRegressor(length_scale=1.6, sigma_f=1.5, sigma_n=1e-6, kernel="matern52").fit(log_gd_train, y_train_cy)

log_gd_test = np.linspace(-2.0, 3.5, 60)
y_true_cy = carreau_log_eta(log_gd_test)
mu_cy, std_cy = gp_cy.predict(log_gd_test)

# Compare against a global degree-3 polynomial fit:
poly_coef = np.polyfit(log_gd_train, y_train_cy, deg=3)
y_poly_cy = np.polyval(poly_coef, log_gd_test)

rmse_gp = float(np.sqrt(np.mean((mu_cy - y_true_cy) ** 2)))
rmse_poly = float(np.sqrt(np.mean((y_poly_cy - y_true_cy) ** 2)))
_, std_gap = gp_cy.predict(np.array([1.0]))
_, std_node = gp_cy.predict(np.array([0.5]))

print(f"Matern-5/2 GP test RMSE = {rmse_gp:.5f} decades | Cubic polynomial RMSE = {rmse_poly:.5f} decades")
print(f"Predictive std at data-gap midpoint (log_gd=1.0): {std_gap[0]:.5f} vs training node (log_gd=0.5): {std_node[0]:.2e}")
assert rmse_gp < 0.015 and rmse_gp < 0.35 * rmse_poly
assert (std_gap[0] / max(std_node[0], 1e-12)) > 100.0
''',
        "post3_md": r'''**What Demonstration 3 shows.** The data are nine points of a Carreau viscosity curve with assumed parameters, over $5.5$ decades of shear rate. The Gaussian process has an RMSE of $0.0095$ decades on $60$ test points, about $2\ \%$ in viscosity, against $0.044$ decades for a cubic polynomial fitted to the same points. In the widest gap between the data, at $\log_{10}\dot\gamma = 1$, the predictive standard deviation is $0.135$ decades; at the neighbouring data point it is $10^{-6}$. The model reports where it has not been informed.

---

## 4. What if: sensitivity to the parameters

What happens when noisy replicate or closely spaced rheometer measurements are fitted with different measurement-noise parameters $\sigma_n \in \{10^{-6}, 10^{-3}, 2.5\times 10^{-2}, 10^{-1}, 5\times 10^{-1}\}$? When $\sigma_n$ is set much smaller than the true sensor noise $\sigma_{\mathrm{true}} = 0.025$, the model interpolates the noise; when $\sigma_n$ is of the order of $\sigma_{\mathrm{true}}$, the model smooths it, and the $95\ \%$ interval for a new measurement is $[\mu_* - 1.96\sqrt{\sigma_*^2 + \sigma_n^2},\, \mu_* + 1.96\sqrt{\sigma_*^2 + \sigma_n^2}]$.''',
        "demo4_code": r'''heading("Demonstration 4: Noise Nugget sigma_n Sensitivity on Noisy Rheometer Measurements")
rng_01 = np.random.default_rng(2026)
y_noisy_cy = y_train_cy + rng_01.normal(0.0, 0.025, size=len(log_gd_train))

print(f"{'sigma_n':>10s} | {'Train Max Diff':>14s} | {'Clean Test RMSE':>15s} | {'Log Marginal Likelihood':>23s}")
print("-" * 72)
rmses_n = []
for sn in [1e-6, 1e-3, 2.5e-2, 1e-1, 5e-1]:
    g_n = kernels_gp.GaussianProcessRegressor(length_scale=1.6, sigma_f=1.5, sigma_n=sn, kernel="matern52").fit(log_gd_train, y_noisy_cy)
    m_tr, _ = g_n.predict(log_gd_train)
    m_te, _ = g_n.predict(log_gd_test)
    tr_diff = float(np.max(np.abs(m_tr - y_noisy_cy)))
    te_rmse = float(np.sqrt(np.mean((m_te - y_true_cy) ** 2)))
    rmses_n.append(te_rmse)
    print(f"{sn:10.1e} | {tr_diff:14.5f} | {te_rmse:15.5f} | {g_n.log_marginal_likelihood_:23.4f}")

assert rmses_n[2] < rmses_n[-1], "a noise term equal to the true noise must do better than sigma_n = 0.5"
''',
        "post4_md": r'''**What Demonstration 4 shows.** Gaussian noise of standard deviation $0.025$ decades has been added to the nine points. With $\sigma_n \le 10^{-3}$ the model interpolates the noisy values, and its error against the noise-free curve is $0.0249$. With $\sigma_n = 0.025$, the true noise, the error is $0.0242$; with $\sigma_n = 0.1$ it is the smallest of the five, $0.0185$; and with $\sigma_n = 0.5$ the model smooths too much ($0.0445$). The log marginal likelihood is largest for the smallest $\sigma_n$ and falls as $\sigma_n$ grows: with nine points and the other two hyperparameters fixed, it does not identify the noise level.

---

## Inside the algorithm

Below we implement the complete Cholesky GP `.fit()` and `.predict()` equations (Eq. 1.2–1.4) by hand in pure NumPy and verify digit-for-digit agreement ($< 10^{-12}$) against `kernels_gp.GaussianProcessRegressor`.''',
        "inside_code": r'''heading("Inside the Algorithm: Pure-NumPy Cholesky Kriging vs. the Library (kernels_gp)")
X_tr_alg = log_gd_train[:, None]
X_te_alg = np.array([[-1.5], [0.25], [1.0], [2.5]])
ell_a, sf_a, sn_a = 1.6, 1.5, 1e-4

# By hand (pure NumPy): a Cholesky factorization and two triangular solves
K_tr = kernels_gp.matern52_kernel(X_tr_alg, X_tr_alg, length_scale=ell_a, sigma_f=sf_a)
K_y = K_tr + (sn_a ** 2) * np.eye(len(y_train_cy))
L_hand = np.linalg.cholesky(K_y)
alpha_hand = np.linalg.solve(L_hand.T, np.linalg.solve(L_hand, y_train_cy))

K_s = kernels_gp.matern52_kernel(X_tr_alg, X_te_alg, length_scale=ell_a, sigma_f=sf_a)
mu_hand = K_s.T @ alpha_hand
v_hand = np.linalg.solve(L_hand, K_s)
std_hand = np.sqrt(np.maximum(0.0, (sf_a ** 2) - np.sum(v_hand ** 2, axis=0)))

# Library:
gp_lib = kernels_gp.GaussianProcessRegressor(length_scale=ell_a, sigma_f=sf_a, sigma_n=sn_a, kernel="matern52").fit(log_gd_train, y_train_cy)
mu_lib, std_lib = gp_lib.predict(X_te_alg.ravel())

print("by hand (pure NumPy) mu_* :", np.round(mu_hand, 8))
print("library               mu_* :", np.round(mu_lib, 8))
print(f"Max |mu_hand - mu_lib| = {np.max(np.abs(mu_hand - mu_lib)):.3e} | Max |std_hand - std_lib| = {np.max(np.abs(std_hand - std_lib)):.3e}")
assert np.max(np.abs(mu_hand - mu_lib)) < 1e-12 and np.max(np.abs(std_hand - std_lib)) < 1e-12
''',
        "ex1_prompt": r'''Verify on `log_gd_test = np.linspace(-2.0, 3.5, 60)` that the Matérn-5/2 Cholesky GP predicts the Carreau–Yasuda log-viscosity curve with an RMSE under $0.015\text{ decades}$, and confirm that the predictive variance $\sigma_*^2(x)$ at the midpoint of the largest training gap ($x = 1.0$) is at least $100\times$ larger than at the training point $x = 0.5$.''',
        "ex2_prompt": r'''Demonstrate the duplicate-observation rank breakdown when $\sigma_n = 0$: construct a training set containing two nearly identical rheometer measurements $x_1 = 0.50000000$ and $x_2 = 0.50000001$, show that the unregularized Gram matrix $\mathbf{K}$ has condition number $\kappa(\mathbf{K}) > 10^{15}$, and verify that adding a physical measurement nugget $\sigma_n = 10^{-3}$ reduces $\kappa(\mathbf{K}_y)$ below $10^7$ so Cholesky factorization succeeds cleanly.''',
        "ex3_prompt": r'''Implement a function `draw_gp_posterior_samples(gp, x_grid, n_samples=5, seed=42)` that computes the full $M\times M$ posterior covariance matrix $\boldsymbol{\Sigma}_* = \mathbf{K}_{**} - \mathbf{V}^\top \mathbf{V}$ (where $\mathbf{V} = \mathbf{L}^{-1}\mathbf{K}_*$) and draws $n_{\mathrm{samples}}$ continuous random viscosity curves via Cholesky factorization of $\boldsymbol{\Sigma}_* + 10^{-10}\mathbf{I}$. Verify that the diagonal of $\boldsymbol{\Sigma}_*$ matches `gp.predict(x_grid)[1]**2` to $< 10^{-12}$.''',
        "ex1_code": r'''mu_ex1, std_ex1 = gp_cy.predict(log_gd_test)
rmse_decades = float(np.sqrt(np.mean((mu_ex1 - carreau_log_eta(log_gd_test)) ** 2)))
_, std_gap1 = gp_cy.predict(np.array([1.0]))
_, std_node1 = gp_cy.predict(np.array([0.5]))
var_ratio = float((std_gap1[0] ** 2) / max(std_node1[0] ** 2, 1e-18))
print(f"Carreau-Yasuda GP test RMSE = {rmse_decades:.5f} decades | Gap/node variance ratio = {var_ratio:.1e}x")
assert rmse_decades < 0.015 and var_ratio > 100.0
''',
        "ex2_code": r'''x_dup = np.array([-1.0, 0.0, 0.50000000, 0.50000001, 1.5, 2.5])[:, None]
K_raw = kernels_gp.matern52_kernel(x_dup, x_dup, length_scale=1.2, sigma_f=1.0)
cond_raw = float(np.linalg.cond(K_raw))
K_reg = K_raw + (1e-3 ** 2) * np.eye(len(x_dup))
cond_reg = float(np.linalg.cond(K_reg))
L_reg = np.linalg.cholesky(K_reg)
print(f"Duplicate-node condition number: raw K = {cond_raw:.3e} -> nugget-regularized K_y = {cond_reg:.3e}")
assert cond_raw > 1e14 and cond_reg < 1e7 and L_reg.shape == (6, 6)
''',
        "ex3_code": r'''def draw_gp_posterior_samples(gp: kernels_gp.GaussianProcessRegressor, x_grid: np.ndarray, n_samples: int = 5, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    xs = np.asarray(x_grid, dtype=float)[:, None]
    K_s = gp._eval_kernel(gp.X_train_, xs)
    K_ss = gp._eval_kernel(xs, xs)
    mu = K_s.T @ gp.alpha_
    V = np.linalg.solve(gp.L_, K_s)
    Sigma_post = K_ss - V.T @ V
    L_post = np.linalg.cholesky(Sigma_post + 1e-10 * np.eye(len(xs)))
    rng_s = np.random.default_rng(seed)
    Z = rng_s.normal(size=(len(xs), n_samples))
    samples = mu[:, None] + L_post @ Z
    return Sigma_post, samples

Sigma_p, samp_curves = draw_gp_posterior_samples(gp_cy, log_gd_test, n_samples=5, seed=42)
_, std_ref = gp_cy.predict(log_gd_test)
diag_err = float(np.max(np.abs(np.diag(Sigma_p) - (std_ref ** 2))))
print(f"Posterior covariance diagonal vs std^2 max error: {diag_err:.3e} | Samples shape: {samp_curves.shape}")
assert diag_err < 1e-12 and samp_curves.shape == (len(log_gd_test), 5)
''',
        "ex1_exp": r'''At the training node $x = 0.5$, the cross-covariance vector $\mathbf{k}_*$ nearly equals the corresponding column of $\mathbf{K}_y$, so $\|\mathbf{L}^{-1}\mathbf{k}_*\|_2^2 \approx \sigma_f^2 - \sigma_n^2$ and $\sigma_*^2(0.5) \approx 10^{-12}$. At the gap midpoint $x = 1.0$ (distance $0.5$ from the nearest measurements), correlation decays and $\sigma_*^2(1.0)$ is larger by a factor of $2\times 10^{10}$.''',
        "ex2_exp": r'''Two replicate experiments at the same state $x_i \approx x_j$ produce two identical rows in $\mathbf{K}$, making $\mathbf{K}$ rank-deficient ($\lambda_{\min}(\mathbf{K}) \to 0$). Adding the diagonal noise variance $+\sigma_n^2\mathbf{I}$ shifts every eigenvalue up by $\sigma_n^2 = 10^{-6}$, bounding $\kappa(\mathbf{K}_y) \le (\lambda_{\max} + \sigma_n^2)/\sigma_n^2 < 10^7$.''',
        "ex3_takeaway": r'''**Discussion.** While `gp.predict(x_grid)` computes only the diagonal variance $\sigma_*^2(x_m) = K_{**}^{(m,m)} - \|\mathbf{v}_m\|_2^2$ in $\mathcal{O}(NM)$ time, the full spatial cross-covariance $\boldsymbol{\Sigma}_* = \mathbf{K}_{**} - \mathbf{V}^\top\mathbf{V}$ retains off-diagonal correlations so posterior sample paths $\mathbf{f}_* = \boldsymbol{\mu}_* + \mathbf{L}_*\mathbf{z}$ remain smooth ($C^2$) and pinch tightly through every training node.''',
    },
    {
        "num": r'''02''',
        "slug": r'''02_gp_marginal_likelihood_and_hyperparameter_tuning''',
        "title": r'''2. The marginal likelihood and automatic relevance determination''',
        "hook": r'''A kernel has hyperparameters, at least a length-scale and a noise level, and the predictions depend on them. The log marginal likelihood scores a choice of hyperparameters from the training data alone: one of its terms rewards the fit, another penalizes flexibility. With a separate length-scale for each input, the same score finds which inputs matter. The lecture also shows the limits of the score with few data.''',
        "objectives": [
            r'''Separate the log marginal likelihood into its data-fit term and its complexity term.''',
            r'''Choose a length-scale by maximizing the marginal likelihood, and compare the choice with the error on test points.''',
            r'''Write a kernel with one length-scale for each input (`kernels_gp.ard_rbf_kernel`).''',
            r'''Use these length-scales to tell an input that matters from one that does not.''',
        ],
        "theory_md": r'''## 1. Principles and governing equations

Instead of optimizing individual function values $\mathbf{f}$, empirical Bayes (Type-II maximum likelihood) selects the kernel hyperparameters $\boldsymbol{\theta} = (\ell, \sigma_f, \sigma_n)$ by maximizing the marginal density of the observations $\mathbf{y} \sim \mathcal{N}(\mathbf{0}, \mathbf{K}_y)$ after integrating out $\mathbf{f}$:

$$
p(\mathbf{y}\mid \mathbf{X}, \boldsymbol{\theta}) = \int p(\mathbf{y}\mid \mathbf{f}, \sigma_n)\,p(\mathbf{f}\mid \mathbf{X}, \ell, \sigma_f)\,\mathrm{d}\mathbf{f} = \frac{1}{(2\pi)^{N/2}|\mathbf{K}_y|^{1/2}}\exp\!\left(-\frac{1}{2}\mathbf{y}^\top \mathbf{K}_y^{-1}\mathbf{y}\right) \tag{1.1}
$$

Using the Cholesky factor $\mathbf{L}\mathbf{L}^\top = \mathbf{K}_y$ and dual weights $\boldsymbol{\alpha} = \mathbf{K}_y^{-1}\mathbf{y}$, the **log marginal likelihood (LML)** separates into three interpretable terms:

$$
\log p(\mathbf{y}\mid \mathbf{X}, \boldsymbol{\theta}) = \underbrace{-\frac{1}{2}\mathbf{y}^\top \boldsymbol{\alpha}}_{\text{data-fit term}} \;\underbrace{-\;\sum_{i=1}^N \log L_{ii}}_{\text{Occam complexity penalty}} \;-\;\frac{N}{2}\log(2\pi) \tag{1.2}
$$

- **Wiggly regime ($\ell \to 0$):** $\mathbf{K}_y \to (\sigma_f^2 + \sigma_n^2)\mathbf{I}_N$; the model memorizes every point independently, incurring a severe determinant complexity penalty $-\frac{1}{2}\log|\mathbf{K}_y|$.
- **Stiff regime ($\ell \to \infty$):** $\mathbf{K}_y$ approaches a rank-1 constant matrix plus $\sigma_n^2\mathbf{I}_N$; the complexity penalty is tiny, but the model cannot bend to fit the data, causing the data-fit penalty $-\frac{1}{2}\mathbf{y}^\top\mathbf{K}_y^{-1}\mathbf{y}$ to become very large.

In $D$-dimensional process problems $\mathbf{x} \in \mathbb{R}^D$, different inputs have different physical sensitivities. The **anisotropic automatic relevance determination (ARD)** kernel assigns an independent length-scale $\ell_d > 0$ to each coordinate $d = 1,\dots,D$:

$$
k_{\mathrm{ARD}}(\mathbf{x}, \mathbf{x}') = \sigma_f^2 \exp\!\left(-\frac{1}{2}\sum_{d=1}^D \frac{(x_d - x'_d)^2}{\ell_d^2}\right) \tag{1.3}
$$

When an input coordinate $x_d$ has zero physical effect on $y$, maximizing LML drives $\ell_d \to \infty$ (relevance $\ell_d^{-2} \to 0$), automatically pruning that feature from the distance metric.''',
        "demo1_code": r'''heading("Demonstration 1: Dissecting Bayesian Occam's Razor Across Length-Scales")
x_obs_2 = np.linspace(0.0, 4.0, 12)
y_obs_2 = np.sin(1.6 * x_obs_2)
ell_grid_2 = np.array([0.12, 0.25, 0.90, 4.50, 8.00])

print(f"{'ell':>6s} | {'Data-Fit (-0.5 y^T a)':>21s} | {'Complexity (-sum log L)':>23s} | {'Total LML':>12s} | {'Remark':>22s}")
print("-" * 96)
lmls_2, rows_2 = [], []
for lv in ell_grid_2:
    gp = kernels_gp.GaussianProcessRegressor(length_scale=float(lv), sigma_f=1.0, sigma_n=1e-3, kernel="matern52").fit(x_obs_2, y_obs_2)
    data_fit = -0.5 * float(np.dot(y_obs_2, gp.alpha_))
    comp_pen = -float(np.sum(np.log(np.diag(gp.L_))))
    lmls_2.append(gp.log_marginal_likelihood_)
    rows_2.append((lv, data_fit, comp_pen))
for i, (lv, data_fit, comp_pen) in enumerate(rows_2):
    diag = "largest of the five" if i == int(np.argmax(lmls_2)) else ("poor fit to the data" if data_fit < -10.0 else "small complexity term")
    print(f"{lv:6.2f} | {data_fit:21.3f} | {comp_pen:23.3f} | {lmls_2[i]:12.3f} | {diag:>22s}")

assert int(np.argmax(lmls_2)) == 2, "of these five values, the intermediate length-scale has the largest LML"
''',
        "post1_md": r'''**What Demonstration 1 shows.** The data are $12$ points of $\sin(1.6x)$. The data-fit term $-\tfrac12\mathbf{y}^\top\boldsymbol{\alpha}$ is about $-2$ for $\ell \le 0.9$ and collapses for $\ell \ge 4.5$ ($-142$, then $-1698$), where the prior is too stiff to follow the sine. The term $-\sum_i \ln L_{ii}$ rises from $0.004$ to $53$: a smoother prior spreads its probability over fewer functions, and is rewarded for it if it still fits. Of the five values, $\ell = 0.9$ has the largest sum, $-1.6$. Demonstration 4 repeats the search on a finer grid.

---

## 2. Numerical walkthrough

Let us now trace how the $N\times N$ anisotropic ARD kernel matrix $\mathbf{K}_{\mathrm{ARD}}$ (Eq. 1.3) transforms coordinate distances when $\boldsymbol{\ell} = [\ell_1, \ell_2, \ell_3]$ weights three process inputs: reactor temperature $x_1$, catalyst loading $x_2$, and ambient barometric humidity $x_3$ (an irrelevant spectator variable).''',
        "demo2_code": r'''heading("Demonstration 2: Anisotropic ARD Distance Rescaling & Gram Matrix Construction")
X_proc = np.array([
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],  # shifted in active temperature x1 only
    [0.0, 0.0, 1.0],  # shifted in spectator humidity x3 only
])
ls_ard = np.array([0.50, 1.20, 20.0])  # short ell_1=0.5 (highly active), huge ell_3=20.0 (irrelevant)
K_ard = kernels_gp.ard_rbf_kernel(X_proc, X_proc, length_scales=ls_ard, sigma_f=1.0)

print("ARD Kernel Matrix K_ard for [base, +Delta_x1 (active), +Delta_x3 (spectator)]:")
print(np.round(K_ard, 6))
print(f"Correlation drop along active x1 (Delta=1)   : k(x0, x1) = {K_ard[0, 1]:.6f}")
print(f"Correlation drop along spectator x3 (Delta=1): k(x0, x2) = {K_ard[0, 2]:.6f}")
assert K_ard[0, 1] < 0.15 and K_ard[0, 2] > 0.998
''',
        "post2_md": r'''**What Demonstration 2 shows.** With $\ell_1 = 0.5$ and $\ell_3 = 20$, a unit step along $x_1$ reduces the covariance to $e^{-2} = 0.1353$, and a unit step along $x_3$ leaves it at $e^{-1/800} = 0.99875$. A long length-scale makes the model nearly insensitive to that input.

---

## 3. Worked case study

Suppose a process development team measures catalyst conversion across $N = 24$ pilot-plant runs where two process inputs are logged: normalized reactor temperature $x_1 \in [0, 3]$ and a spectator purge-gas pressure sensor $x_2 \in [0, 3]$, while true conversion depends purely on $x_1$ via $y(x_1, x_2) = \cos(1.5x_1) + 0.25\sin(x_1)$. Compare an isotropic 2-D GP ($\ell_1 = \ell_2 = 0.9$) against an anisotropic ARD GP ($\ell_1 = 0.9, \ell_2 = 12.0$) on both log marginal likelihood and out-of-sample test RMSE.''',
        "demo3_code": r'''heading("Demonstration 3: ARD Feature Relevance Discovery vs. Isotropic 2-D Kriging")
rng_02 = np.random.default_rng(2026)
X_tr_2d = rng_02.uniform(0.0, 3.0, size=(24, 2))
f_true_2d = lambda X: np.cos(1.5 * X[:, 0]) + 0.25 * np.sin(X[:, 0])
y_tr_2d = f_true_2d(X_tr_2d)

X_te_2d = rng_02.uniform(0.0, 3.0, size=(80, 2))
y_te_2d = f_true_2d(X_te_2d)

def eval_ard_gp(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, ls: list[float], sigma_n: float = 1e-2) -> tuple[float, np.ndarray]:
    n = len(y_tr)
    K = kernels_gp.ard_rbf_kernel(X_tr, X_tr, np.array(ls), sigma_f=1.0) + (sigma_n ** 2) * np.eye(n)
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_tr))
    lml = float(-0.5 * np.dot(y_tr, alpha) - np.sum(np.log(np.diag(L))) - 0.5 * n * np.log(2.0 * np.pi))
    K_s = kernels_gp.ard_rbf_kernel(X_tr, X_te, np.array(ls), sigma_f=1.0)
    return lml, K_s.T @ alpha

lml_iso, pred_iso = eval_ard_gp(X_tr_2d, y_tr_2d, X_te_2d, [0.9, 0.9])
lml_ard, pred_ard = eval_ard_gp(X_tr_2d, y_tr_2d, X_te_2d, [0.9, 12.0])
lml_rev, pred_rev = eval_ard_gp(X_tr_2d, y_tr_2d, X_te_2d, [12.0, 0.9])

rmse_iso = float(np.sqrt(np.mean((pred_iso - y_te_2d) ** 2)))
rmse_ard = float(np.sqrt(np.mean((pred_ard - y_te_2d) ** 2)))
rmse_rev = float(np.sqrt(np.mean((pred_rev - y_te_2d) ** 2)))

print(f"Isotropic [0.9,  0.9] : LML = {lml_iso:8.2f} | Test RMSE = {rmse_iso:.5f}")
print(f"True ARD  [0.9, 12.0] : LML = {lml_ard:8.2f} | Test RMSE = {rmse_ard:.5f}")
print(f"Reversed  [12.0, 0.9] : LML = {lml_rev:8.2f} | Test RMSE = {rmse_rev:.5f}")
assert lml_ard > lml_iso + 10.0 and lml_ard > lml_rev + 30.0
assert rmse_ard < 0.25 * rmse_iso
''',
        "post3_md": r'''**What Demonstration 3 shows.** The response depends on $x_1$ only. With a long length-scale for the irrelevant input ($\ell = [0.9, 12]$) the log marginal likelihood is $53.5$ and the test RMSE $0.0034$. With equal length-scales ($[0.9, 0.9]$) they are $20.2$ and $0.041$, twelve times the error, because differences in the irrelevant input make two runs at the same $x_1$ look far apart. With the length-scales exchanged the model fails ($-3445$ and $0.33$). The marginal likelihood ranks the three in the order of their test errors.

---

## 4. What if: sensitivity to the parameters

Let us sweep a fine 1-D grid of candidate length-scales $\ell \in [0.2, 3.2]$ on our 1-D reaction profile and verify that the length-scale $\ell_{\mathrm{LML}}^*$ chosen by maximizing log marginal likelihood on training data alone closely aligns with the length-scale $\ell_{\mathrm{test}}^*$ that minimizes held-out test RMSE.''',
        "demo4_code": r'''heading("Demonstration 4: Fine Grid Sweep of LML vs. Out-of-Sample Test RMSE")
x_dense_2 = np.linspace(0.0, 4.0, 100)
y_dense_2 = np.sin(1.6 * x_dense_2)
ell_candidates = np.array([0.20, 0.40, 0.65, 0.90, 1.15, 1.50, 2.20, 3.20])

print(f"{'Candidate ell':>13s} | {'Log Marginal Likelihood':>23s} | {'Held-Out Test RMSE':>18s}")
print("-" * 62)
lml_list, rmse_list = [], []
for lv in ell_candidates:
    g = kernels_gp.GaussianProcessRegressor(length_scale=float(lv), sigma_f=1.0, sigma_n=1e-3, kernel="matern52").fit(x_obs_2, y_obs_2)
    mu_d, _ = g.predict(x_dense_2)
    rmse_d = float(np.sqrt(np.mean((mu_d - y_dense_2) ** 2)))
    lml_list.append(g.log_marginal_likelihood_)
    rmse_list.append(rmse_d)
    print(f"{lv:13.2f} | {g.log_marginal_likelihood_:23.4f} | {rmse_d:18.6f}")

best_lml_ell = float(ell_candidates[int(np.argmax(lml_list))])
best_rmse_ell = float(ell_candidates[int(np.argmin(rmse_list))])
lml_chosen_rmse = float(rmse_list[int(np.argmax(lml_list))])
print(f"\nLML-optimal ell = {best_lml_ell:.2f} (Test RMSE = {lml_chosen_rmse:.6f}) | Test-RMSE-optimal ell = {best_rmse_ell:.2f}")
assert 0.90 <= best_lml_ell <= 2.20 and lml_chosen_rmse < 5e-3
''',
        "post4_md": r'''**What Demonstration 4 shows.** On the finer grid the log marginal likelihood is largest at $\ell = 2.2$ ($4.56$), where the test RMSE is $0.00058$. The test error itself is smallest at $\ell = 3.2$ ($0.00038$), where the marginal likelihood has already fallen to $-14.8$. The marginal likelihood, which uses the training points alone, selects a length-scale close to the best one, and not the best one. The value $\ell = 0.9$ of Demonstration 1 was the best of five coarse values only.

---

## Inside the algorithm

Below we implement both `ard_rbf_kernel` and the Cholesky log marginal likelihood (Eq. 1.2–1.3) by hand in pure NumPy and verify exact agreement ($< 10^{-12}$) with `engml_3_frontier.kernels_gp`.''',
        "inside_code": r'''heading("Inside the Algorithm: Pure-NumPy ARD Kernel & Log Marginal Likelihood vs. the Library")
ls_test = np.array([0.75, 1.80])
sf_test = 1.15
A_scaled = X_tr_2d[:6] / ls_test[None, :]
B_scaled = X_tr_2d[:4] / ls_test[None, :]
sq_d = np.sum((A_scaled[:, None, :] - B_scaled[None, :, :]) ** 2, axis=-1)
K_ard_hand = (sf_test ** 2) * np.exp(-0.5 * sq_d)
K_ard_lib = kernels_gp.ard_rbf_kernel(X_tr_2d[:6], X_tr_2d[:4], ls_test, sigma_f=sf_test)

# Log marginal likelihood by hand vs GaussianProcessRegressor.log_marginal_likelihood_:
gp_chk2 = kernels_gp.GaussianProcessRegressor(length_scale=0.95, sigma_f=1.1, sigma_n=2e-3, kernel="matern52").fit(x_obs_2, y_obs_2)
K_m = kernels_gp.matern52_kernel(x_obs_2[:, None], x_obs_2[:, None], length_scale=0.95, sigma_f=1.1) + (2e-3 ** 2) * np.eye(len(x_obs_2))
L_m = np.linalg.cholesky(K_m)
alpha_m = np.linalg.solve(L_m.T, np.linalg.solve(L_m, y_obs_2))
lml_hand = float(-0.5 * np.dot(y_obs_2, alpha_m) - np.sum(np.log(np.diag(L_m))) - 0.5 * len(x_obs_2) * np.log(2.0 * np.pi))

print(f"by hand (pure NumPy) LML = {lml_hand:.10f}")
print(f"library               LML = {gp_chk2.log_marginal_likelihood_:.10f}")
print(f"Max |K_ard_hand - K_ard_lib| = {np.max(np.abs(K_ard_hand - K_ard_lib)):.3e} | |LML_hand - LML_lib| = {abs(lml_hand - gp_chk2.log_marginal_likelihood_):.3e}")
assert np.max(np.abs(K_ard_hand - K_ard_lib)) < 1e-12
assert abs(lml_hand - gp_chk2.log_marginal_likelihood_) < 1e-12
''',
        "ex1_prompt": r'''Given a 2-D process dataset where $y(x_1, x_2) = \cos(1.5 x_1)$ depends strongly on temperature $x_1$ and is independent of spectator pressure $x_2$, compare the log marginal likelihood of an anisotropic ARD kernel with $\boldsymbol{\ell}_A = [0.8, 10.0]$ against a reversed ARD kernel $\boldsymbol{\ell}_B = [10.0, 0.8]$ and verify that $\mathrm{LML}(\boldsymbol{\ell}_A) > \mathrm{LML}(\boldsymbol{\ell}_B) + 25$.''',
        "ex2_prompt": r'''Examine what goes wrong when the hyperparameters are tuned on the training error (the training MSE) alone: show that on `x_obs_2, y_obs_2` with $\sigma_n = 10^{-3}$, the degenerate delta-kernel $\ell = 0.02$ achieves near-zero training MSE ($< 10^{-11}$) yet its out-of-sample test RMSE at midpoints is $> 50\times$ worse than the LML-optimal $\ell = 0.90$.''',
        "ex3_prompt": r'''Implement a function `tune_gp_hyperparameters_grid(x_train, y_train, ell_grid, sigma_n_grid, kernel='matern52')` that searches a 2-D grid of $(\ell, \sigma_n)$ pairs by maximizing `log_marginal_likelihood_` and returns `{'best_ell', 'best_sigma_n', 'best_lml', 'model'}`. Verify on noisy data ($y = \sin(1.6x) + \varepsilon$ with $\sigma_\varepsilon = 0.03$) that it selects $\ell \in [0.6, 2.5]$ and $\sigma_n \in [0.01, 0.05]$.''',
        "ex1_code": r'''rng_e2 = np.random.default_rng(2026)
X_e2 = rng_e2.uniform(0.0, 3.0, size=(20, 2))
y_e2 = np.cos(1.5 * X_e2[:, 0])

lml_good, _ = eval_ard_gp(X_e2, y_e2, X_e2, [0.8, 10.0], sigma_n=1e-2)
lml_bad, _ = eval_ard_gp(X_e2, y_e2, X_e2, [10.0, 0.8], sigma_n=1e-2)
print(f"ARD LML (active x1 short l1=0.8, inactive x2 long l2=10.0): {lml_good:8.2f}")
print(f"ARD LML (reversed l1=10.0, l2=0.8)                        : {lml_bad:8.2f}")
assert lml_good > lml_bad + 25.0
''',
        "ex2_code": r'''x_mid_2 = 0.5 * (x_obs_2[:-1] + x_obs_2[1:])
y_mid_true = np.sin(1.6 * x_mid_2)
ells_audit = [0.02, 0.10, 0.90, 3.00]
tr_mses, te_rmses = [], []
for lv in ells_audit:
    g_a = kernels_gp.GaussianProcessRegressor(length_scale=lv, sigma_f=1.0, sigma_n=1e-3, kernel="matern52").fit(x_obs_2, y_obs_2)
    m_tr, _ = g_a.predict(x_obs_2)
    m_te, _ = g_a.predict(x_mid_2)
    tr_mses.append(float(np.mean((m_tr - y_obs_2) ** 2)))
    te_rmses.append(float(np.sqrt(np.mean((m_te - y_mid_true) ** 2))))
    print(f"ell = {lv:4.2f} | Train MSE = {tr_mses[-1]:.3e} | Clean Midpoint RMSE = {te_rmses[-1]:.5f} | LML = {g_a.log_marginal_likelihood_:8.3f}")

assert tr_mses[0] < 1e-11 and te_rmses[0] > 50.0 * te_rmses[2]
''',
        "ex3_code": r'''def tune_gp_hyperparameters_grid(
    x_train: np.ndarray, y_train: np.ndarray, ell_grid: np.ndarray, sigma_n_grid: np.ndarray, kernel: str = "matern52"
) -> dict:
    best_lml = -float("inf")
    best_res = {}
    for lv in ell_grid:
        for sn in sigma_n_grid:
            gp_cand = kernels_gp.GaussianProcessRegressor(length_scale=float(lv), sigma_f=1.0, sigma_n=float(sn), kernel=kernel).fit(x_train, y_train)
            if gp_cand.log_marginal_likelihood_ > best_lml:
                best_lml = gp_cand.log_marginal_likelihood_
                best_res = {"best_ell": float(lv), "best_sigma_n": float(sn), "best_lml": best_lml, "model": gp_cand}
    return best_res

x_tune_2 = np.linspace(0.0, 4.0, 28)
y_noisy_2 = np.sin(1.6 * x_tune_2) + rng_e2.normal(0.0, 0.03, size=len(x_tune_2))
tuned = tune_gp_hyperparameters_grid(x_tune_2, y_noisy_2, np.array([0.15, 0.4, 0.9, 1.4, 6.0]), np.array([1e-5, 0.015, 0.03, 0.25]))
print(f"Tuned GP: best_ell = {tuned['best_ell']:.2f} | best_sigma_n = {tuned['best_sigma_n']:.4f} | best_lml = {tuned['best_lml']:.3f}")
assert 0.6 <= tuned["best_ell"] <= 2.5 and 0.01 <= tuned["best_sigma_n"] <= 0.05
''',
        "ex1_exp": r'''When $\boldsymbol{\ell}_B = [10.0, 0.8]$ assigns a long length-scale $\ell_1 = 10.0$ to the true active temperature $x_1$, the covariance matrix forces $f(x_1, x_2)$ to be nearly flat along $x_1$ and attempts to explain the $\cos(1.5x_1)$ variation as rapid noise fluctuations along $x_2$, causing the quadratic data-fit penalty $-\frac{1}{2}\mathbf{y}^\top\mathbf{K}_y^{-1}\mathbf{y}$ to collapse.''',
        "ex2_exp": r'''As $\ell \to 0.02 \ll \Delta x$, $\mathbf{K} \to \sigma_f^2\mathbf{I}_N$, so the GP memorizes every noisy training point (tiny training MSE $< 10^{-12}$), but at every midpoint $x_*$ between training nodes $\mathbf{k}_* \approx \mathbf{0}$, causing the prediction to collapse to zero. Only the log marginal likelihood's determinant penalty prevents this delta-kernel collapse.''',
        "ex3_takeaway": r'''**Discussion.** Jointly maximizing the marginal likelihood over $(\ell, \sigma_n)$ separates true structural signal variations (here $\ell = 1.4$) from uncorrelated high-frequency measurement noise (captured by $\sigma_n \approx 0.03$) without needing a separate validation dataset.''',
    },
    {
        "num": r'''03''',
        "slug": r'''03_derivative_informed_gp_thermodynamic_slopes''',
        "title": r'''3. Gaussian processes with derivative observations''',
        "hook": r'''In thermodynamics and transport the derivative of a quantity is often easier to measure than the quantity itself: a volume is the pressure derivative of a free energy, a flux is the gradient of a concentration. Because differentiation is linear, the derivative of a Gaussian process is again a Gaussian process, and measured slopes can be combined with measured values in one model. The lecture derives the covariances that this needs and measures what the slopes add.''',
        "objectives": [
            r'''Derive the covariance between a value and a slope, and between two slopes, for the squared-exponential kernel.''',
            r'''Assemble the joint covariance matrix of values and slopes with the correct sign of its off-diagonal blocks.''',
            r'''Reconstruct a function from two values and several slopes (`kernels_gp.gp_1d_with_derivative_observations`).''',
            r'''Measure how the error depends on the number of slopes, and show that slopes alone cannot fix the level of the function.''',
        ],
        "theory_md": r'''## 1. Principles and governing equations

In classical thermodynamics, the fundamental differential of molar Gibbs energy $G(T, P)$ ($\mathrm{J\,mol^{-1}}$) gives:

$$
\mathrm{d}G = -S_m\,\mathrm{d}T + V_m\,\mathrm{d}P \quad \Longrightarrow \quad \left(\frac{\partial G}{\partial P}\right)_T = V_m(T, P), \qquad \left(\frac{\partial G}{\partial T}\right)_P = -S_m(T, P) \tag{1.1}
$$

If we place a smooth Gaussian process prior $f(x) \sim \mathcal{GP}(0, k(x, x'))$ on a thermodynamic potential along pressure coordinate $x = P_r$, then by linearity of expectation and differentiation:

$$
k_{fd}(x, x') = \mathrm{Cov}\!\left(f(x), \frac{\mathrm{d}f(x')}{\mathrm{d}x'}\right) = \frac{\partial k(x, x')}{\partial x'}, \qquad
k_{df}(x, x') = \mathrm{Cov}\!\left(\frac{\mathrm{d}f(x)}{\mathrm{d}x}, f(x')\right) = \frac{\partial k(x, x')}{\partial x} \tag{1.2}
$$

$$
k_{dd}(x, x') = \mathrm{Cov}\!\left(\frac{\mathrm{d}f(x)}{\mathrm{d}x}, \frac{\mathrm{d}f(x')}{\mathrm{d}x'}\right) = \frac{\partial^2 k(x, x')}{\partial x\,\partial x'} \tag{1.3}
$$

For the squared-exponential (RBF) kernel $k(x, x') = \sigma_f^2 \exp\!\left(-\frac{(x - x')^2}{2\ell^2}\right)$, let $d = x - x'$. Differentiating with respect to the **second argument** $x'$ vs. the **first argument** $x$ yields:

$$
k_{fd}(x, x') = +\frac{x - x'}{\ell^2}\,k(x, x'), \qquad
k_{df}(x, x') = -\frac{x - x'}{\ell^2}\,k(x, x') = -k_{fd}(x, x') \tag{1.4}
$$

$$
k_{dd}(x, x') = \left(\frac{1}{\ell^2} - \frac{(x - x')^2}{\ell^4}\right)k(x, x') \tag{1.5}
$$

Given $N_v$ value observations $\mathbf{y}_v$ at $\mathbf{x}_v$ and $N_d$ derivative observations $\mathbf{y}'_d$ at $\mathbf{x}_d$, the joint $(N_v + N_d)\times(N_v + N_d)$ covariance matrix is symmetric positive definite:

$$
\mathbf{K}_{\mathrm{joint}} = \begin{pmatrix} \mathbf{K}_{vv} & \mathbf{K}_{vd} \\ \mathbf{K}_{vd}^\top & \mathbf{K}_{dd} \end{pmatrix} + \sigma_n^2\mathbf{I}_{N_v + N_d}, \qquad
\mathbf{y}_{\mathrm{joint}} = \begin{pmatrix} \mathbf{y}_v \\ \mathbf{y}'_d \end{pmatrix} \tag{1.6}
$$''',
        "demo1_code": r'''heading("Demonstration 1: Value-Derivative Cross-Covariance k_fd & Derivative Covariance k_dd")
ell_3, sf_3 = 1.20, 1.00
d_lags = np.array([-1.8, -1.2, -0.6, 0.0, 0.6, 1.2, 1.8])
k_ff_vals = (sf_3 ** 2) * np.exp(-0.5 * (d_lags ** 2) / (ell_3 ** 2))
k_fd_vals = (d_lags / (ell_3 ** 2)) * k_ff_vals
k_df_vals = -(d_lags / (ell_3 ** 2)) * k_ff_vals
k_dd_vals = (1.0 / (ell_3 ** 2) - (d_lags ** 2) / (ell_3 ** 4)) * k_ff_vals

print(" d = x - x' |     k_ff(d) |  k_fd(d) = dk/dx' |  k_df(d) = dk/dx |     k_dd(d)")
print("-" * 78)
for dl, k0, kfd, kdf, kdd in zip(d_lags, k_ff_vals, k_fd_vals, k_df_vals, k_dd_vals):
    print(f"{dl:11.2f} | {k0:11.6f} | {kfd:17.6f} | {kdf:16.6f} | {kdd:11.6f}")

assert abs(k_fd_vals[3]) == 0.0, "At zero lag x == x', f(x) and f'(x) are uncorrelated!"
assert np.allclose(k_df_vals, -k_fd_vals, atol=1e-15), "Antisymmetry k_df(x, x') == -k_fd(x, x') must hold."
assert np.isclose(k_dd_vals[3], (sf_3 ** 2) / (ell_3 ** 2), rtol=1e-15)
''',
        "post1_md": r'''**What Demonstration 1 shows.** Two things can be read from the table. First, $k_{fd}(0) = 0$: for a stationary prior, the value of the function at a point says nothing about the sign of its slope at the same point. Second, the covariance of two slopes, $k_{dd}$, is $\sigma_f^2/\ell^2 = 0.694$ at zero separation, passes through zero at $|d| = \ell = 1.2$ and is negative beyond: a function that rises at $x$ tends to fall at a distance larger than $\ell$. The columns $k_{fd}$ and $k_{df}$ differ in sign only.

---

## 2. Numerical walkthrough

Let us assemble the joint $6\times 6$ block covariance matrix $\mathbf{K}_{\mathrm{joint}}$ for $N_v = 2$ value observations at $x_v \in \{0.0, 3.0\}$ and $N_d = 4$ slope observations at $x_d \in \{0.0, 1.0, 2.0, 3.0\}$, verify that its eigenvalues are strictly positive, and show what happens if a programmer forgets the antisymmetry minus sign (writing `K_df = k_fd(xd, xv)` instead of `K_vd.T`).''',
        "demo2_code": r'''heading("Demonstration 2: Block Covariance Assembly & The Sign of the Lower-Left Block")
xv_3 = np.array([0.0, 3.0])
xd_3 = np.array([0.0, 1.0, 2.0, 3.0])
l2 = ell_3 ** 2
l4 = l2 ** 2

def k_ff_mat(a, b):
    d = a[:, None] - b[None, :]
    return np.exp(-0.5 * (d ** 2) / l2)

def k_fd_mat(a, b):
    d = a[:, None] - b[None, :]
    return (d / l2) * k_ff_mat(a, b)

def k_dd_mat(a, b):
    d = a[:, None] - b[None, :]
    return (1.0 / l2 - (d ** 2) / l4) * k_ff_mat(a, b)

K_vv = k_ff_mat(xv_3, xv_3)
K_vd = k_fd_mat(xv_3, xd_3)
K_dd = k_dd_mat(xd_3, xd_3)

K_joint_good = np.block([[K_vv, K_vd], [K_vd.T, K_dd]]) + 1e-8 * np.eye(6)
# Buggy assembly forgetting that dk/dx = -dk/dx' (using +k_fd(xd, xv) in the lower-left block):
K_joint_buggy = np.block([[K_vv, K_vd], [k_fd_mat(xd_3, xv_3), K_dd]])

eigs_good = np.linalg.eigvalsh(K_joint_good)
sym_err_good = float(np.max(np.abs(K_joint_good - K_joint_good.T)))
sym_err_buggy = float(np.max(np.abs(K_joint_buggy - K_joint_buggy.T)))
print(f"Correct block K_joint: symmetry error = {sym_err_good:.1e} | min eigenvalue = {np.min(eigs_good):.4e}")
print(f"Buggy sign block K   : symmetry error = {sym_err_buggy:.4f} (Breaks symmetry & Cholesky)")
assert sym_err_good == 0.0 and np.min(eigs_good) > 0.0 and sym_err_buggy > 0.4
''',
        "post2_md": r'''**What Demonstration 2 shows.** Because $k_{df}(x_d, x_v) = -k_{fd}(x_d, x_v)$, the lower-left block of the joint covariance matrix is the transpose of the upper-right block; the matrix is symmetric and its smallest eigenvalue is positive ($1.8\times 10^{-3}$). If the minus sign is left out, the matrix is no longer symmetric (the difference from its transpose is $0.98$) and is not a covariance matrix.

---

## 3. Worked case study

The test function is $g(x) = \cos x$ on $[0, 3]$, with derivative $-\sin x$. It stands for a potential whose derivative can be measured: for a free energy, for example, the pressure derivative is a volume. Two values are given, at the ends of the interval, and four slopes, at $x = 0, 1, 2, 3$. The model with the two values alone is compared with the model that also uses the slopes.''',
        "demo3_code": r'''heading("Demonstration 3: Reconstructing a Function from 2 End Values and 4 Slopes (cos x as a Test Function)")
x_grid_3 = np.linspace(0.0, 3.0, 40)
y_true_3 = np.cos(x_grid_3)

gp_val_only = kernels_gp.GaussianProcessRegressor(length_scale=1.2, sigma_f=1.0, sigma_n=1e-5, kernel="rbf").fit(xv_3, np.cos(xv_3))
mu_no_deriv, std_no_deriv = gp_val_only.predict(x_grid_3)

mu_deriv, std_deriv = kernels_gp.gp_1d_with_derivative_observations(
    xv_3, np.cos(xv_3), xd_3, -np.sin(xd_3), x_grid_3, length_scale=1.2, sigma_f=1.0, sigma_n=1e-5
)

err_plain = float(np.max(np.abs(mu_no_deriv - y_true_3)))
err_deriv = float(np.max(np.abs(mu_deriv - y_true_3)))
mean_std_plain = float(np.mean(std_no_deriv))
mean_std_deriv = float(np.mean(std_deriv))

print(f"Value-Only GP (2 endpoints)          : Max error = {err_plain:.5f} | Mean predictive std = {mean_std_plain:.5f}")
print(f"Derivative-Informed GP (+4 slopes)   : Max error = {err_deriv:.5f} | Mean predictive std = {mean_std_deriv:.5f}")
print(f"Error reduction factor: {err_plain / err_deriv:.1f}x | Uncertainty reduction factor: {mean_std_plain / mean_std_deriv:.1f}x")
assert err_deriv < 0.10 * err_plain and mean_std_deriv < 0.10 * mean_std_plain
''',
        "post3_md": r'''**What Demonstration 3 shows.** The test function is $\cos x$ on $[0, 3]$; it stands for a potential, such as a free energy, whose derivative is easier to measure than the potential itself. From the two end values alone, the largest error of the posterior mean is $0.066$ and the mean predictive standard deviation is $0.48$. Adding four values of the slope reduces them to $0.0045$ and $0.023$, by factors of $15$ and $21$, without a further value of the function.

---

## 4. What if: sensitivity to the parameters

How many slopes are needed? The number of slopes is varied from one to nine, once with the two end values and once with a single value at the left end, to see whether slopes can replace values.''',
        "demo4_code": r'''heading("Demonstration 4: Sensitivity to Number of Slope Measurements N_d & Single-Anchor Integration")
print(f"{'N_d slopes':>10s} | {'2-Anchor Max Error':>18s} | {'2-Anchor Mean Std':>17s} | {'1-Anchor (P=0) Max Error':>24s}")
print("-" * 78)
errs_2a, errs_1a = [], []
for n_d in [1, 2, 4, 6, 9]:
    xd_sub = np.linspace(0.0, 3.0, n_d)
    mu_2a, std_2a = kernels_gp.gp_1d_with_derivative_observations(
        np.array([0.0, 3.0]), np.cos(np.array([0.0, 3.0])), xd_sub, -np.sin(xd_sub), x_grid_3, length_scale=1.2, sigma_f=1.0, sigma_n=1e-5
    )
    mu_1a, _ = kernels_gp.gp_1d_with_derivative_observations(
        np.array([0.0]), np.cos(np.array([0.0])), xd_sub, -np.sin(xd_sub), x_grid_3, length_scale=1.2, sigma_f=1.0, sigma_n=1e-5
    )
    e2 = float(np.max(np.abs(mu_2a - y_true_3)))
    e1 = float(np.max(np.abs(mu_1a - y_true_3)))
    errs_2a.append(e2)
    errs_1a.append(e1)
    print(f"{n_d:10d} | {e2:18.6f} | {float(np.mean(std_2a)):17.6f} | {e1:24.6f}")

assert errs_2a[-1] < 2e-4 and errs_1a[-1] < 1e-3, "Even a single reference value g(0) + 9 slopes reconstructs g(P) to < 1e-3!"
''',
        "post4_md": r'''**What Demonstration 4 shows.** The last column uses one value of the function, at the left end, and $N_d$ slopes. With one or two slopes the error is about $1$: the function is not determined. With four slopes it is $0.024$, with six $0.0027$ and with nine $3\times 10^{-5}$. With enough slopes the model integrates the derivative from the one anchor, and the second anchor adds little ($2\times 10^{-6}$ against $3\times 10^{-5}$ at nine slopes).

---

## Inside the algorithm

Below we implement `gp_1d_with_derivative_observations` from scratch in pure NumPy and verify exact agreement ($< 10^{-12}$) against `engml_3_frontier.kernels_gp.gp_1d_with_derivative_observations`.''',
        "inside_code": r'''heading("Inside the Algorithm: Pure-NumPy Block-Cholesky Derivative GP vs. the Library")
xv_a = np.array([0.0, 3.0])
yv_a = np.cos(xv_a)
xd_a = np.array([0.0, 1.0, 2.0, 3.0])
dyd_a = -np.sin(xd_a)
xs_a = np.array([0.5, 1.5, 2.5])
sn_a3 = 1e-5

# By hand (pure NumPy):
K_joint_a = np.block([[k_ff_mat(xv_a, xv_a), k_fd_mat(xv_a, xd_a)], [k_fd_mat(xv_a, xd_a).T, k_dd_mat(xd_a, xd_a)]])
K_joint_a += (sn_a3 ** 2) * np.eye(len(xv_a) + len(xd_a))
y_joint_a = np.concatenate([yv_a, dyd_a])
L_a = np.linalg.cholesky(K_joint_a)
alpha_a = np.linalg.solve(L_a.T, np.linalg.solve(L_a, y_joint_a))
K_s_a = np.vstack([k_ff_mat(xv_a, xs_a), k_fd_mat(xs_a, xd_a).T])
mu_hand_3 = K_s_a.T @ alpha_a
v_a = np.linalg.solve(L_a, K_s_a)
std_hand_3 = np.sqrt(np.maximum(0.0, 1.0 - np.sum(v_a ** 2, axis=0)))

# Library:
mu_lib_3, std_lib_3 = kernels_gp.gp_1d_with_derivative_observations(
    xv_a, yv_a, xd_a, dyd_a, xs_a, length_scale=ell_3, sigma_f=1.0, sigma_n=sn_a3
)

print("by hand (pure NumPy) mu_* :", np.round(mu_hand_3, 8))
print("library               mu_* :", np.round(mu_lib_3, 8))
print(f"Max |mu_hand - mu_lib| = {np.max(np.abs(mu_hand_3 - mu_lib_3)):.3e} | Max |std_hand - std_lib| = {np.max(np.abs(std_hand_3 - std_lib_3)):.3e}")
assert np.max(np.abs(mu_hand_3 - mu_lib_3)) < 1e-12 and np.max(np.abs(std_hand_3 - std_lib_3)) < 1e-12
''',
        "ex1_prompt": r'''Reconstruct the dimensionless isothermal Gibbs departure curve $g(P_r) = \ln(1 + 0.5 P_r) - 0.15 P_r$ over $P_r \in [0, 3]$ from only 2 endpoint value measurements at $P_r \in \{0.0, 3.0\}$ plus 4 compressibility-derived slope measurements $g'(P_r) = \frac{0.5}{1 + 0.5 P_r} - 0.15$ at $P_r \in \{0.0, 1.0, 2.0, 3.0\}$, verifying max interpolation error $< 4 \times 10^{-3}$.''',
        "ex2_prompt": r'''Audit what happens if you attempt to condition a GP on **only** derivative observations ($N_v = 0$, no reference value anchor $g(0)$): compare the derivative-informed GP anchored at $P_r = 0$ ($g(0) = 0$) when the true curve is shifted by an additive datum offset $g_{\mathrm{shifted}}(P_r) = g(P_r) + 5.0$, and verify that without the reference value anchor $g(0) = 5.0$, slope observations alone cannot identify the additive integration constant $+C_0$.''',
        "ex3_prompt": r'''Implement a function `predict_gp_value_and_slope(x_val, y_val, x_deriv, dy_deriv, x_star, length_scale=1.8, sigma_f=1.0, sigma_n=1e-6)` that uses the joint dual weights $\boldsymbol{\alpha} = \mathbf{K}_{\mathrm{joint}}^{-1}\mathbf{y}_{\mathrm{joint}}$ to predict **both** the posterior mean potential $\mu_f(x_*)$ and the posterior mean slope $\mu_{f'}(x_*) = \mathbf{k}_{df}(x_*, \mathbf{x}_v)\boldsymbol{\alpha}_v + \mathbf{k}_{dd}(x_*, \mathbf{x}_d)\boldsymbol{\alpha}_d$. Verify that $\mu_{f'}(p_s)$ matches $g'(p_s)$ to within $1.5 \times 10^{-2}$.''',
        "ex1_code": r'''g_fn = lambda p: np.log(1.0 + 0.5 * p) - 0.15 * p
dg_fn = lambda p: 0.5 / (1.0 + 0.5 * p) - 0.15

p_v = np.array([0.0, 3.0])
p_d = np.array([0.0, 1.0, 2.0, 3.0])
p_s = np.linspace(0.0, 3.0, 50)
mu_g, _ = kernels_gp.gp_1d_with_derivative_observations(p_v, g_fn(p_v), p_d, dg_fn(p_d), p_s, length_scale=1.8, sigma_f=1.0, sigma_n=1e-6)
max_err_g = float(np.max(np.abs(mu_g - g_fn(p_s))))
print(f"Derivative-GP max error on Gibbs departure curve: {max_err_g:.3e}")
assert max_err_g < 4e-3
''',
        "ex2_code": r'''# Pure derivative conditioning (N_v = 0) leaves the integration datum centered at the zero-mean GP prior:
K_dd_only = k_dd_mat(p_d, p_d) + 1e-10 * np.eye(len(p_d))
alpha_d_only = np.linalg.solve(K_dd_only, dg_fn(p_d))
mu_no_anchor = k_fd_mat(p_s, p_d) @ alpha_d_only

# Anchoring the thermodynamic reference state g(0) = 5.0 (modelling departure from reference datum g_ref = 5.0):
g_ref = 5.0
mu_dep, _ = kernels_gp.gp_1d_with_derivative_observations(
    np.array([0.0]), np.array([0.0]), p_d, dg_fn(p_d), p_s, length_scale=1.8, sigma_f=1.0, sigma_n=1e-6
)
mu_with_anchor = g_ref + mu_dep
err_no_anchor = float(np.max(np.abs(mu_no_anchor - (g_fn(p_s) + 5.0))))
err_with_anchor = float(np.max(np.abs(mu_with_anchor - (g_fn(p_s) + 5.0))))
print(f"Shifted potential g(P)+5: Unanchored slopes max error = {err_no_anchor:.3f} | 1-anchor (g(0)=5) max error = {err_with_anchor:.4f}")
assert err_no_anchor > 4.5 and err_with_anchor < 0.02
''',
        "ex3_code": r'''def predict_gp_value_and_slope(
    x_val: np.ndarray, y_val: np.ndarray, x_deriv: np.ndarray, dy_deriv: np.ndarray, x_star: np.ndarray,
    length_scale: float = 1.8, sigma_f: float = 1.0, sigma_n: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    xv = np.asarray(x_val, dtype=float).ravel()
    yv = np.asarray(y_val, dtype=float).ravel()
    xd = np.asarray(x_deriv, dtype=float).ravel()
    dyd = np.asarray(dy_deriv, dtype=float).ravel()
    xs = np.asarray(x_star, dtype=float).ravel()
    l2_loc, l4_loc = length_scale ** 2, length_scale ** 4

    k0 = lambda a, b: (sigma_f ** 2) * np.exp(-0.5 * ((a[:, None] - b[None, :]) ** 2) / l2_loc)
    kfd = lambda a, b: ((a[:, None] - b[None, :]) / l2_loc) * k0(a, b)
    kdf = lambda a, b: -((a[:, None] - b[None, :]) / l2_loc) * k0(a, b)
    kdd = lambda a, b: (1.0 / l2_loc - ((a[:, None] - b[None, :]) ** 2) / l4_loc) * k0(a, b)

    K_j = np.block([[k0(xv, xv), kfd(xv, xd)], [kfd(xv, xd).T, kdd(xd, xd)]]) + (sigma_n ** 2) * np.eye(len(xv) + len(xd))
    L_j = np.linalg.cholesky(K_j)
    alpha_j = np.linalg.solve(L_j.T, np.linalg.solve(L_j, np.concatenate([yv, dyd])))

    mu_f = np.hstack([k0(xs, xv), kfd(xs, xd)]) @ alpha_j
    mu_df = np.hstack([kdf(xs, xv), kdd(xs, xd)]) @ alpha_j
    return mu_f, mu_df

mu_f_ex3, mu_df_ex3 = predict_gp_value_and_slope(p_v, g_fn(p_v), p_d, dg_fn(p_d), p_s)
slope_err = float(np.max(np.abs(mu_df_ex3 - dg_fn(p_s))))
print(f"Posterior slope prediction max error |mu_f'(P) - g'(P)|: {slope_err:.3e}")
assert slope_err < 1.5e-2 and np.max(np.abs(mu_f_ex3 - mu_g)) < 1e-12
''',
        "ex1_exp": r'''The curve $g(P_r) = \ln(1 + 0.5P_r) - 0.15P_r$, used here as a synthetic stand-in for a free-energy departure, rises over $[0, 3]$ with a slope that falls from $0.35$ to $0.05$ (its maximum is at $P_r = 14/3$, outside the interval). Two end values say nothing about this curvature. The four slopes do, and the reconstruction is within $3.7\times 10^{-3}$ of the curve.''',
        "ex2_exp": r'''Because differentiation annihilates any constant offset $\frac{\mathrm{d}}{\mathrm{d}P}(g(P) + C_0) = g'(P)$, derivative observations carry zero information about the thermodynamic reference datum $C_0 = g(0)$. At least one value observation ($N_v \ge 1$) is required to anchor the constant of integration.''',
        "ex3_takeaway": r'''**Discussion.** Because the posterior mean $\mu_f(x_*) = \sum_i \alpha_{v,i} k(x_*, x_{v,i}) + \sum_j \alpha_{d,j} k_{fd}(x_*, x_{d,j})$ is a linear combination of smooth kernel functions, its exact derivative $\mu_{f'}(x_*) = \mathrm{d}\mu_f/\mathrm{d}x_*$ is given by replacing $k(x_*, x_v)$ with $k_{df}(x_*, x_v)$ and $k_{fd}(x_*, x_d)$ with $k_{dd}(x_*, x_d)$. The predicted slope is within $5.9\times 10^{-3}$ of the exact one.''',
    },
    {
        "num": r'''04''',
        "slug": r'''04_physics_boundary_conditioned_and_multifidelity_gp''',
        "title": r'''4. Boundary conditions and multi-fidelity models''',
        "hook": r'''Two kinds of prior knowledge can be given to a Gaussian process as data. A boundary condition on the derivative, such as zero flux at a plane of symmetry, is a derivative observation in the sense of Lecture 3. A cheap approximate model of the response, such as a simulation, can supply the shape of the response while a few expensive measurements supply the level; this is multi-fidelity modelling, or co-kriging. Both are tested here on functions for which the exact answer is known.''',
        "objectives": [
            r'''Condition a Gaussian process on boundary conditions for the derivative.''',
            r'''State the autoregressive two-level model $f_H = \rho f_L + \delta$ (`kernels_gp.multifidelity_cokriging_1d`).''',
            r'''Compare the two-level model with a model of the expensive data alone.''',
            r'''Find how many expensive runs the cheap model replaces in a synthetic example.''',
        ],
        "theory_md": r'''## 1. Principles and governing equations

### 1.1 Gaussian processes that satisfy a boundary condition
Inside a symmetric catalyst slab ($x \in [0, 1]$) or cylindrical pipe ($r \in [0, R]$), symmetry about the centerline $x = 0$ requires zero diffusive or conductive gradient:

$$
\left.\frac{\mathrm{d}c}{\mathrm{d}x}\right|_{x=0} = 0, \qquad
\left.-D_{\mathrm{eff}}\frac{\mathrm{d}c}{\mathrm{d}x}\right|_{x=1} = N_A(1) \quad (\text{surface molar flux, }\mathrm{mol\,m^{-2}\,s^{-1}}) \tag{1.1}
$$

By feeding $(x_d = 0,\, y'_d = 0)$ as a synthetic derivative observation into `gp_1d_with_derivative_observations`, every draw from the GP posterior satisfies the symmetry condition $c'(0) = 0$ at the centreline, to within the small noise assigned to that observation, and no measurement is needed for it.

### 1.2 Kennedy–O'Hagan multi-fidelity co-Kriging (2000)
Suppose we have $N_L$ cheap low-fidelity model evaluations $(\mathbf{x}_L, \mathbf{y}_L)$ (e.g., Raoult's law or GGA-DFT calculations) and $N_H \ll N_L$ expensive high-fidelity laboratory measurements $(\mathbf{x}_H, \mathbf{y}_H)$ (e.g., high-pressure VLE cell or hybrid-functional HSE06/experiment). **Kennedy & O'Hagan (2000)** model the high-fidelity truth $f_H(x)$ autoregressively:

$$
f_H(x) = \rho\,f_L(x) + \delta(x), \qquad
f_L(x) \sim \mathcal{GP}(0, k_L(x, x')), \quad \delta(x) \sim \mathcal{GP}(0, k_\delta(x, x')) \tag{1.2}
$$

where $\rho \in \mathbb{R}$ is the multiplicative cross-fidelity scaling factor and $\delta(x)$ is an independent **smooth discrepancy GP** with correlation length-scale $\ell_\delta > \ell_L$. Given low-fidelity values $\mathbf{y}_L(\mathbf{x}_H)$ evaluated at the high-fidelity locations $\mathbf{x}_H$, the observed discrepancy at $\mathbf{x}_H$ is:

$$
\boldsymbol{\delta}_{\mathrm{obs}} = \mathbf{y}_H - \rho\,\mathbf{y}_L(\mathbf{x}_H), \qquad
\hat{\rho} = \frac{\mathbf{y}_L(\mathbf{x}_H)^\top \mathbf{y}_H}{\|\mathbf{y}_L(\mathbf{x}_H)\|_2^2} \tag{1.3}
$$

The resulting multi-fidelity posterior mean and variance at any query point $x_*$ combine both GPs:

$$
\mu_H(x_*) = \hat{\rho}\,\mu_L(x_*) + \mu_\delta(x_*), \qquad
\sigma_H^2(x_*) = \hat{\rho}^2\,\sigma_L^2(x_*) + \sigma_\delta^2(x_*) \tag{1.4}
$$''',
        "demo1_code": r'''heading("Demonstration 1: Conditioning on the Symmetry Condition c'(0) = 0 of a Catalyst Slab")
phi_4 = 2.0
c_exact_fn = lambda x: np.cosh(phi_4 * x) / np.cosh(phi_4)
dc_exact_fn = lambda x: phi_4 * np.sinh(phi_4 * x) / np.cosh(phi_4)

xv_cat = np.array([0.0, 0.5, 1.0])
yv_cat = c_exact_fn(xv_cat)
xs_cat = np.linspace(0.0, 1.0, 41)

# Unconditioned GP (values only at x = 0, 0.5, 1.0) vs Boundary-Conditioned GP (adds c'(0)=0 and surface flux c'(1)):
mu_uncond, _ = kernels_gp.GaussianProcessRegressor(length_scale=1.1, sigma_f=1.0, sigma_n=1e-6, kernel="rbf").fit(xv_cat, yv_cat).predict(xs_cat)
mu_bc, std_bc = kernels_gp.gp_1d_with_derivative_observations(
    xv_cat, yv_cat, np.array([0.0, 1.0]), dc_exact_fn(np.array([0.0, 1.0])), xs_cat, length_scale=1.1, sigma_f=1.0, sigma_n=1e-6
)

x_eps = np.array([0.0, 1e-4])          # slope of each posterior mean at the centre, by a small one-sided difference
m_eps_u, _ = kernels_gp.GaussianProcessRegressor(length_scale=1.1, sigma_f=1.0, sigma_n=1e-6, kernel="rbf").fit(xv_cat, yv_cat).predict(x_eps)
m_eps_b, _ = kernels_gp.gp_1d_with_derivative_observations(
    xv_cat, yv_cat, np.array([0.0, 1.0]), dc_exact_fn(np.array([0.0, 1.0])), x_eps, length_scale=1.1, sigma_f=1.0, sigma_n=1e-6
)
slope0_uncond = float((m_eps_u[1] - m_eps_u[0]) / 1e-4)
slope0_bc = float((m_eps_b[1] - m_eps_b[0]) / 1e-4)
err_uncond = float(np.max(np.abs(mu_uncond - c_exact_fn(xs_cat))))
err_bc = float(np.max(np.abs(mu_bc - c_exact_fn(xs_cat))))

print(f"Unconditioned GP (3 pts)        : Max error = {err_uncond:.5f} | Centerline slope dc/dx(0) = {slope0_uncond:+.5f}")
print(f"Boundary-Conditioned GP (+BCs)  : Max error = {err_bc:.5f} | Centerline slope dc/dx(0) = {slope0_bc:+.5f}")
assert err_bc < 5e-3 and err_bc < 0.25 * err_uncond and abs(slope0_bc) < 0.15 * abs(slope0_uncond)
''',
        "post1_md": r'''**What Demonstration 1 shows.** The exact profile is that of a first-order reaction in a catalyst slab, $c(x) = \cosh(\phi x)/\cosh\phi$ with $\phi = 2$, known at three points. The model conditioned on the three values alone has a largest error of $0.045$ and a slope of $-0.20$ at the centre, where symmetry requires zero. Conditioning also on the two derivatives at the boundaries, $c'(0) = 0$ and the flux at the surface, reduces the error to $0.0035$, thirteen times smaller, and the slope at the centre to $6\times 10^{-5}$.

---

## 2. Numerical walkthrough

Now let us walk step by step through Kennedy–O'Hagan multi-fidelity co-Kriging (Eq. 1.2–1.4). Suppose our true high-fidelity response surface is $f_H(x) = 1.25\sin(2.5\pi x) + 0.30x + 0.10$ on $x \in [0, 1]$, and our cheap low-fidelity model is $f_L(x) = \sin(2.5\pi x)$. Notice that $f_H(x)$ oscillates rapidly ($\ell_L \approx 0.25$), so 4 sparse lab points $x_H \in \{0.0, 0.33, 0.67, 1.0\}$ are well below the Nyquist sampling rate of $f_H(x)$. However, the **discrepancy** $\delta(x) = f_H(x) - \rho f_L(x)$ is just a smooth linear drift $0.30x + 0.10$ ($\ell_\delta \approx 0.90$), which 4 points can determine easily.''',
        "demo2_code": r'''heading("Demonstration 2: Step-by-Step Decomposition of f_H(x) = rho * f_L(x) + delta(x)")
x_low_4 = np.linspace(0.0, 1.0, 35)
# two synthetic functions: a cheap model ("Sim") and the response it approximates ("Lab")
f_low_fn = lambda x: np.sin(2.5 * np.pi * x)
f_high_fn = lambda x: 1.25 * np.sin(2.5 * np.pi * x) + 0.30 * x + 0.10

x_high_4 = np.array([0.0, 0.33, 0.67, 1.0])
y_low_all = f_low_fn(x_low_4)
y_high_obs = f_high_fn(x_high_4)
y_low_at_high = f_low_fn(x_high_4)

x_star_4 = np.linspace(0.0, 1.0, 80)
mf_res = kernels_gp.multifidelity_cokriging_1d(
    x_low_4, y_low_all, x_high_4, y_high_obs, y_low_at_high, x_star_4,
    length_scale_low=0.25, length_scale_delta=0.90, sigma_n=1e-5
)

print(f"Estimated cross-fidelity scaling factor rho = {mf_res['rho']:.5f}")
print(f"{'x_high':>8s} | {'y_high (Lab)':>13s} | {'y_low (Sim)':>12s} | {'Discrepancy delta = y_H - rho*y_L':>34s}")
print("-" * 76)
for xh, yh, ylh in zip(x_high_4, y_high_obs, y_low_at_high):
    d_val = yh - mf_res["rho"] * ylh
    print(f"{xh:8.2f} | {yh:13.5f} | {ylh:12.5f} | {d_val:34.5f}")

assert 1.15 <= mf_res["rho"] <= 1.45
''',
        "post2_md": r'''**What Demonstration 2 shows.** Both functions are synthetic: the cheap model is $\sin(2.5\pi x)$ and the response it approximates is $1.25$ times it plus a linear trend. The scaling factor is estimated as $\hat\rho = 1.374$ from four points (the value used to generate the data is $1.25$). The four values of the response range from $-0.76$ to $1.65$; after $\hat\rho\,y_L$ is subtracted, the discrepancy ranges from $0.10$ to $0.41$. The second Gaussian process has only this smaller and smoother remainder to learn.

---

## 3. Worked case study

Let us benchmark our multi-fidelity co-Kriging surrogate (35 cheap low-fidelity simulations + 4 high-fidelity laboratory runs) against:
1. **Low-fidelity simulation only** ($f_L(x)$ uncorrected for scale $\rho = 1.25$ and drift $0.30x + 0.10$), and
2. **Single-fidelity high-fidelity GP** trained on the 4 laboratory runs alone.''',
        "demo3_code": r'''heading("Demonstration 3: Multi-Fidelity Co-Kriging vs. Single-Fidelity GP on 4 Sparse Lab Runs")
gp_sf = kernels_gp.GaussianProcessRegressor(length_scale=0.35, sigma_f=1.5, sigma_n=1e-5, kernel="matern52").fit(x_high_4, y_high_obs)
mu_sf, std_sf = gp_sf.predict(x_star_4)

y_true_star = f_high_fn(x_star_4)
rmse_low_only = float(np.sqrt(np.mean((f_low_fn(x_star_4) - y_true_star) ** 2)))
rmse_sf = float(np.sqrt(np.mean((mu_sf - y_true_star) ** 2)))
rmse_mf = float(np.sqrt(np.mean((mf_res["mu"] - y_true_star) ** 2)))

print(f"1. Uncorrected Low-Fidelity Baseline (35 sim pts) : RMSE = {rmse_low_only:.5f}")
print(f"2. Single-Fidelity GP (4 lab pts only)            : RMSE = {rmse_sf:.5f}")
print(f"3. Kennedy-O'Hagan Multi-Fidelity Co-Kriging      : RMSE = {rmse_mf:.5f} ({rmse_sf / rmse_mf:.1f}x more accurate)")
assert rmse_mf < 0.15 * rmse_sf and rmse_mf < 0.15 * rmse_low_only
''',
        "post3_md": r'''**What Demonstration 3 shows.** On $80$ test points, the cheap model alone has an RMSE of $0.334$, and a Gaussian process fitted to the four values of the response alone has $0.365$: four points cannot resolve the oscillation. Co-kriging, which takes the shape from the $35$ values of the cheap model and the level from the four values of the response, has $0.043$, $8.5$ times smaller.

---

## 4. What if: sensitivity to the parameters

How many high-fidelity laboratory experiments $N_H \in \{3, 4, 6, 8, 12\}$ would a single-fidelity GP need to match the accuracy that multi-fidelity co-Kriging achieves with just $N_H = 3$ or $4$ lab points? Let us run an experimental-budget sweep.''',
        "demo4_code": r'''heading("Demonstration 4: Experimental Budget Sweep — N_H Lab Runs Required for Target Accuracy")
print(f"{'N_H Lab Runs':>12s} | {'Single-Fidelity RMSE':>20s} | {'Multi-Fidelity RMSE':>19s} | {'MF Error Reduction':>18s}")
print("-" * 78)
for n_h in [3, 4, 6, 8, 12]:
    xh_n = np.linspace(0.0, 1.0, n_h)
    yh_n = f_high_fn(xh_n)
    ylh_n = f_low_fn(xh_n)
    mu_s_n, _ = kernels_gp.GaussianProcessRegressor(length_scale=0.30, sigma_f=1.5, sigma_n=1e-5, kernel="matern52").fit(xh_n, yh_n).predict(x_star_4)
    mf_n = kernels_gp.multifidelity_cokriging_1d(
        x_low_4, y_low_all, xh_n, yh_n, ylh_n, x_star_4, length_scale_low=0.25, length_scale_delta=0.90, sigma_n=1e-5
    )
    e_s = float(np.sqrt(np.mean((mu_s_n - y_true_star) ** 2)))
    e_m = float(np.sqrt(np.mean((mf_n["mu"] - y_true_star) ** 2)))
    print(f"{n_h:12d} | {e_s:20.5f} | {e_m:19.5f} | {e_s / max(e_m, 1e-12):17.1f}x")

assert e_m < 0.015
''',
        "post4_md": r'''**What Demonstration 4 shows.** Co-kriging with four values of the response ($0.042$) is as accurate as the single model with six ($0.046$), and with six ($0.0039$) as accurate as the single model with twelve ($0.0042$). In this example the cheap model is worth about half of the expensive runs. With three runs neither model is accurate ($0.11$ and $0.91$).

---

## Inside the algorithm

Below we implement Kennedy–O'Hagan autoregressive multi-fidelity co-Kriging by hand in pure NumPy and verify exact agreement ($< 10^{-12}$) with `engml_3_frontier.kernels_gp.multifidelity_cokriging_1d`.''',
        "inside_code": r'''heading("Inside the Algorithm: Pure-NumPy Kennedy-O'Hagan Co-Kriging vs. the Library")
gp_l_hand = kernels_gp.GaussianProcessRegressor(length_scale=0.25, sigma_f=1.0, sigma_n=1e-5, kernel="matern52").fit(x_low_4, y_low_all)
mu_l_hand, std_l_hand = gp_l_hand.predict(x_star_4)

rho_hand = float(np.dot(y_low_at_high, y_high_obs) / max(float(np.dot(y_low_at_high, y_low_at_high)), 1e-15))
delta_hand = y_high_obs - rho_hand * y_low_at_high
gp_d_hand = kernels_gp.GaussianProcessRegressor(length_scale=0.90, sigma_f=1.0, sigma_n=1e-5, kernel="matern52").fit(x_high_4, delta_hand)
mu_d_hand, std_d_hand = gp_d_hand.predict(x_star_4)

mu_mf_hand = rho_hand * mu_l_hand + mu_d_hand
std_mf_hand = np.sqrt((rho_hand ** 2) * (std_l_hand ** 2) + (std_d_hand ** 2))

diff_mu_mf = float(np.max(np.abs(mu_mf_hand - mf_res["mu"])))
diff_std_mf = float(np.max(np.abs(std_mf_hand - mf_res["std"])))
print(f"by hand (pure NumPy) rho = {rho_hand:.8f} | mu[:3] = {np.round(mu_mf_hand[:3], 6)}")
print(f"library               rho = {mf_res['rho']:.8f} | mu[:3] = {np.round(mf_res['mu'][:3], 6)}")
print(f"Max |mu_hand - mu_lib| = {diff_mu_mf:.3e} | Max |std_hand - std_lib| = {diff_std_mf:.3e}")
assert diff_mu_mf < 1e-12 and diff_std_mf < 1e-12
''',
        "ex1_prompt": r'''Use `gp_1d_with_derivative_observations` to reconstruct the porous catalyst Thiele concentration profile $c(x) = \frac{\cosh(2x)}{\cosh(2)}$ on $x \in [0, 1]$ from 3 interior/boundary concentrations at $x \in \{0.0, 0.5, 1.0\}$ plus the zero-flux symmetry boundary condition $c'(0) = 0$ and surface flux $c'(1) = 2\tanh(2)$, verifying max error $< 5 \times 10^{-3}$.''',
        "ex2_prompt": r'''Audit what happens to multi-fidelity co-Kriging when the discrepancy GP length-scale $\ell_\delta$ is misspecified as too short ($\ell_\delta = 0.04$, much smaller than the high-fidelity point spacing $\Delta x_H = 0.33$): verify that $\mu_\delta(x_*)$ collapses toward zero between high-fidelity nodes, causing test RMSE to degrade by $> 4\times$ compared to $\ell_\delta = 0.90$.''',
        "ex3_prompt": r'''Implement a function `fit_additive_discrepancy_gp(x_low, y_low, x_high, y_high, x_star, rho_fixed=1.0, ell_low=0.25, ell_delta=0.90)` that performs fixed-$\rho$ multi-fidelity fusion and returns the point-by-point variance share $w_\delta(x_*) = \sigma_\delta^2(x_*) / \sigma_H^2(x_*)$ attributable to high-fidelity discrepancy uncertainty. Verify that inside the high-fidelity gap ($x_* = 0.50$), $> 95\%$ of total variance $\sigma_H^2(0.50)$ comes from $\sigma_\delta^2$.''',
        "ex1_code": r'''phi_ex1 = 2.0
c_thiele = lambda x: np.cosh(phi_ex1 * x) / np.cosh(phi_ex1)
dc_thiele = lambda x: phi_ex1 * np.sinh(phi_ex1 * x) / np.cosh(phi_ex1)

xv_ex1 = np.array([0.0, 0.5, 1.0])
xd_ex1 = np.array([0.0, 1.0])
xs_ex1 = np.linspace(0.0, 1.0, 40)
mu_c, _ = kernels_gp.gp_1d_with_derivative_observations(xv_ex1, c_thiele(xv_ex1), xd_ex1, dc_thiele(xd_ex1), xs_ex1, length_scale=1.1, sigma_f=1.0, sigma_n=1e-6)
err_c = float(np.max(np.abs(mu_c - c_thiele(xs_ex1))))
print(f"Boundary-conditioned GP max error on Thiele profile (phi=2.0): {err_c:.3e}")
assert err_c < 5e-3
''',
        "ex2_code": r'''mf_short_delta = kernels_gp.multifidelity_cokriging_1d(
    x_low_4, y_low_all, x_high_4, y_high_obs, y_low_at_high, x_star_4,
    length_scale_low=0.25, length_scale_delta=0.04, sigma_n=1e-5
)
rmse_short_delta = float(np.sqrt(np.mean((mf_short_delta["mu"] - y_true_star) ** 2)))
print(f"Discrepancy length-scale ell_delta = 0.90 (smooth) : Test RMSE = {rmse_mf:.5f}")
print(f"Discrepancy length-scale ell_delta = 0.04 (spiky)  : Test RMSE = {rmse_short_delta:.5f}")
assert rmse_short_delta > 4.0 * rmse_mf
''',
        "ex3_code": r'''def fit_additive_discrepancy_gp(
    x_low: np.ndarray, y_low: np.ndarray, x_high: np.ndarray, y_high: np.ndarray, x_star: np.ndarray,
    rho_fixed: float = 1.25, ell_low: float = 0.25, ell_delta: float = 0.90
) -> dict:
    gp_l = kernels_gp.GaussianProcessRegressor(length_scale=ell_low, sigma_f=1.0, sigma_n=1e-5, kernel="matern52").fit(x_low, y_low)
    mu_l_s, std_l_s = gp_l.predict(x_star)
    mu_l_h, _ = gp_l.predict(x_high)
    delta_h = y_high - rho_fixed * mu_l_h
    gp_d = kernels_gp.GaussianProcessRegressor(length_scale=ell_delta, sigma_f=1.0, sigma_n=1e-5, kernel="matern52").fit(x_high, delta_h)
    mu_d_s, std_d_s = gp_d.predict(x_star)
    var_tot = (rho_fixed ** 2) * (std_l_s ** 2) + (std_d_s ** 2)
    share_delta = (std_d_s ** 2) / np.maximum(var_tot, 1e-18)
    return {"mu": rho_fixed * mu_l_s + mu_d_s, "std": np.sqrt(var_tot), "share_delta": share_delta}

res_add = fit_additive_discrepancy_gp(x_low_4, y_low_all, x_high_4, y_high_obs, np.array([0.50]), rho_fixed=1.25)
print(f"At gap midpoint x*=0.50: mu_H = {res_add['mu'][0]:.5f} | Discrepancy variance share = {res_add['share_delta'][0]*100:.2f}%")
assert res_add["share_delta"][0] > 0.95
''',
        "ex1_exp": r'''Conditioning on $c'(0) = 0$ and $c'(1) = \phi\tanh(\phi)$ pins both endpoint tangents of the reaction–diffusion profile, allowing 3 concentration values to reconstruct the hyperbolic cosine boundary layer across $[0, 1]$ to $3.5\times 10^{-3}$.''',
        "ex2_exp": r'''The fundamental premise of Kennedy–O'Hagan co-Kriging is that the discrepancy $\delta(x) = f_H(x) - \rho f_L(x)$ is **smoother** ($\ell_\delta > \Delta x_H$) than $f_H(x)$ itself. Setting $\ell_\delta = 0.04 \ll \Delta x_H = 0.33$ causes $\mu_\delta(x_*)$ to revert to zero between high-fidelity points, losing the linear bias correction across the interior.''',
        "ex3_takeaway": r'''**Discussion.** Because the low-fidelity grid has 35 dense points across $[0, 1]$, $\sigma_L^2(0.50)$ is tiny, whereas the 4 high-fidelity points leave an unsampled gap around $x_* = 0.50$. Consequently, $>99\%$ of the total multi-fidelity uncertainty $\sigma_H^2(0.50)$ originates from the high-fidelity discrepancy GP $\sigma_\delta^2(0.50)$, guiding where the next lab experiment should be run.''',
    },
    {
        "num": r'''05''',
        "slug": r'''05_bayesian_optimization_expected_improvement_and_ucb''',
        "title": r'''5. Bayesian optimization: three acquisition functions''',
        "hook": r'''When each experiment is expensive, the next one should be chosen with the results of the previous ones in mind. Bayesian optimization fits a Gaussian process to the results so far and places the next experiment where an acquisition function is largest. The lecture derives three acquisition functions, the probability of improvement, the expected improvement and the upper confidence bound, and compares what they do on a synthetic yield curve with one peak and with two.''',
        "objectives": [
            r'''State the probability of improvement, the expected improvement and the upper confidence bound (`bo_active.probability_of_improvement`, `bo_active.expected_improvement`, `bo_active.ucb_acquisition`).''',
            r'''Derive the closed form of the expected improvement and check its limits.''',
            r'''Run a sequential search of eight experiments on a synthetic yield curve and compare it with an evenly spaced design.''',
            r'''Show how the weight on the uncertainty decides whether a search leaves a local maximum.''',
        ],
        "theory_md": r'''## 1. Principles and governing equations

Let $f(\mathbf{x})$ be an expensive experimental objective (such as intermediate yield $Y_B \in [0, 1]$) and let $y_{\mathrm{best}} = \max_{1\le i\le n} y_i$ denote the best yield observed in the first $n$ experiments. At any candidate operating point $\mathbf{x}$, our Gaussian process posterior predicts a normal random variable $Y(\mathbf{x}) \sim \mathcal{N}(\mu(\mathbf{x}), \sigma^2(\mathbf{x}))$.

### 1.1 Probability of Improvement (Kushner, 1964)
The probability that a candidate experiment at $\mathbf{x}$ exceeds $y_{\mathrm{best}} + \xi$ (where $\xi \ge 0$ is an exploration margin) is:

$$
\mathrm{PI}(\mathbf{x}) = \mathbb{P}\!\left(Y(\mathbf{x}) \ge y_{\mathrm{best}} + \xi\right) = \Phi(Z), \qquad
Z(\mathbf{x}) = \frac{\mu(\mathbf{x}) - y_{\mathrm{best}} - \xi}{\sigma(\mathbf{x})} \tag{1.1}
$$

where $\Phi(z) = \frac{1}{2}\left[1 + \mathrm{erf}(z/\sqrt{2})\right]$ and $\phi(z) = \frac{1}{\sqrt{2\pi}}e^{-z^2/2}$ are the standard normal CDF and PDF.

### 1.2 Expected improvement (Mockus, 1978; Jones et al., 1998)
Because $\mathrm{PI}(\mathbf{x})$ treats an infinitesimal gain of $+10^{-6}$ identically to a major yield breakthrough of $+0.25$, it over-exploits points right next to the current best run where $\sigma(\mathbf{x}) \to 0$. **Expected improvement (EI)** takes the expected *magnitude* of positive improvement $I(\mathbf{x}) = \max(0, Y(\mathbf{x}) - y_{\mathrm{best}} - \xi)$:

$$
\mathrm{EI}(\mathbf{x}) = \mathbb{E}\!\left[\max(0, Y(\mathbf{x}) - y_{\mathrm{best}} - \xi)\right] = \underbrace{(\mu(\mathbf{x}) - y_{\mathrm{best}} - \xi)\,\Phi(Z)}_{\text{exploitation term}} + \underbrace{\sigma(\mathbf{x})\,\phi(Z)}_{\text{exploration term}} \tag{1.2}
$$

Notice three exact analytical identities of Eq. (1.2) for $\xi = 0$:
1. **Zero uncertainty ($\sigma \to 0$):** $\mathrm{EI}(\mathbf{x}) \to \max(0, \mu(\mathbf{x}) - y_{\mathrm{best}})$.
2. **At the incumbent mean ($\mu(\mathbf{x}) = y_{\mathrm{best}} \implies Z = 0$):** $\mathrm{EI}(\mathbf{x}) = \frac{\sigma(\mathbf{x})}{\sqrt{2\pi}} \approx 0.3989\,\sigma(\mathbf{x})$.
3. **Monotonicity:** $\frac{\partial \mathrm{EI}}{\partial \mu} = \Phi(Z) > 0$ and $\frac{\partial \mathrm{EI}}{\partial \sigma} = \phi(Z) > 0$.

### 1.3 Gaussian process upper confidence bound (Srinivas et al., 2010)
The **GP-UCB** acquisition function maximizes an optimistic upper quantile of the posterior:

$$
\mathrm{UCB}(\mathbf{x}; \kappa) = \mu(\mathbf{x}) + \kappa\,\sigma(\mathbf{x}), \qquad \kappa \ge 0 \tag{1.3}
$$''',
        "demo1_code": r'''heading("Demonstration 1: Exact Analytical Identities of PI, EI, and GP-UCB")
y_best_5 = 0.75
test_states = [
    ("Deterministic below best (mu=0.60, std=0.00)", 0.60, 0.00),
    ("Deterministic above best (mu=0.95, std=0.00)", 0.95, 0.00),
    ("At incumbent mean, low UQ (mu=0.75, std=0.10)", 0.75, 0.10),
    ("At incumbent mean, high UQ (mu=0.75, std=0.40)", 0.75, 0.40),
    ("Exploratory high UQ (mu=0.65, std=0.50)", 0.65, 0.50),
]

print(f"{'Candidate State Description':46s} | {'PI(xi=0)':>9s} | {'EI(xi=0)':>10s} | {'UCB(k=2)':>9s}")
print("-" * 84)
for desc_s, m_v, s_v in test_states:
    pi_v = float(bo_active.probability_of_improvement(np.array([m_v]), np.array([s_v]), y_best=y_best_5, xi=0.0)[0])
    ei_v = float(bo_active.expected_improvement(np.array([m_v]), np.array([s_v]), y_best=y_best_5, xi=0.0)[0])
    ucb_v = float(bo_active.ucb_acquisition(np.array([m_v]), np.array([s_v]), kappa=2.0)[0])
    print(f"{desc_s:46s} | {pi_v:9.5f} | {ei_v:10.6f} | {ucb_v:9.5f}")

ei_sym_check = float(bo_active.expected_improvement(np.array([0.75]), np.array([0.40]), y_best=0.75, xi=0.0)[0])
assert np.isclose(ei_sym_check, 0.40 / np.sqrt(2.0 * np.pi), rtol=1e-13)
''',
        "post1_md": r'''**What Demonstration 1 shows.** Compare the third row ($\mu = 0.75$, $\sigma = 0.10$) with the fifth ($\mu = 0.65$, $\sigma = 0.50$); the best value so far is $0.75$. The probability of improvement prefers the third ($0.500$ against $0.421$), although it can improve on $0.75$ only slightly. The expected improvement prefers the fifth by a factor of nearly four ($0.153$ against $0.040$), and so does the upper confidence bound ($1.65$ against $0.95$), because they count the size of a possible improvement and not only its probability. The first two rows are the limits without uncertainty: the expected improvement is then $\max(\mu - y_{\mathrm{best}}, 0)$.

---

## 2. Numerical walkthrough

Let us trace a single step of Bayesian optimization on a synthetic yield curve $Y_B(T_{\mathrm{norm}}) = \exp(-2(T_{\mathrm{norm}} - 0.628)^2)\sin(\pi T_{\mathrm{norm}})$ after 3 initial runs at $T_{\mathrm{norm}} \in \{0.10, 0.45, 0.90\}$. We will inspect where `PI`, `EI`, and `UCB` each propose to run Experiment #4.''',
        "demo2_code": r'''heading("Demonstration 2: Where Do PI, EI, and UCB Place Experiment #4?")
def reactor_yield(T_norm: np.ndarray) -> np.ndarray:
    # a synthetic yield curve against a scaled temperature (assumed form)
    return np.exp(-2.0 * ((T_norm - 0.628) ** 2)) * np.sin(np.pi * T_norm)

T_grid = np.linspace(0.05, 0.95, 200)
X_init3 = np.array([0.10, 0.45, 0.90])
y_init3 = reactor_yield(X_init3)
gp_step3 = kernels_gp.GaussianProcessRegressor(length_scale=0.25, sigma_f=1.0, sigma_n=1e-5, kernel="matern52").fit(X_init3, y_init3)
mu_3, std_3 = gp_step3.predict(T_grid)
yb_3 = float(np.max(y_init3))

pi_3 = bo_active.probability_of_improvement(mu_3, std_3, y_best=yb_3, xi=0.005)
ei_3 = bo_active.expected_improvement(mu_3, std_3, y_best=yb_3, xi=0.005)
ucb_3 = bo_active.ucb_acquisition(mu_3, std_3, kappa=2.0)

t_pi = float(T_grid[int(np.argmax(pi_3))])
t_ei = float(T_grid[int(np.argmax(ei_3))])
t_ucb = float(T_grid[int(np.argmax(ucb_3))])
t_star = float(T_grid[int(np.argmax(reactor_yield(T_grid)))])
print(f"Best run so far: T = 0.4500 (Yield = {yb_3:.5f}) | Maximum of the true curve on the grid: T* = {t_star:.4f}")
print(f"Next experiment proposed by PI  (xi=0.005) : T_next = {t_pi:.4f} (distance from incumbent = {abs(t_pi - 0.45):.4f})")
print(f"Next experiment proposed by EI  (xi=0.005) : T_next = {t_ei:.4f} (inside the gap [0.45, 0.90])")
print(f"Next experiment proposed by UCB (kappa=2.0): T_next = {t_ucb:.4f}")
assert t_ei > t_pi and 0.50 < t_ei < 0.75
''',
        "post2_md": r'''**What Demonstration 2 shows.** Three runs have been made, and the best is at $T = 0.45$; the maximum of the true curve is at $T^* = 0.538$. The probability of improvement proposes $T = 0.471$, next to the best point. The expected improvement proposes $0.602$ and the upper confidence bound $0.638$, both inside the gap between the runs at $0.45$ and $0.90$ and beyond the maximum. None of the three reaches the maximum in one step; they differ in how far from the known point they are willing to go.

---

## 3. Worked case study

Now let us run the full 8-experiment closed-loop expected improvement campaign starting from only 2 endpoint measurements $T_0 \in \{0.10, 0.90\}$, and benchmark its **simple regret** $r_n = \max_{T} Y_B(T) - \max_{1\le i\le n} y_i$ against an 8-point uniform grid search.''',
        "demo3_code": r'''heading("Demonstration 3: 8-Experiment Closed-Loop EI Campaign vs. 8-Point Uniform Grid Search")
y_true_max = float(np.max(reactor_yield(T_grid)))
X_exp = np.array([0.10, 0.90])
y_exp = reactor_yield(X_exp)

print(f"{'Run #':>5s} | {'Selected T_norm':>15s} | {'Observed Yield':>14s} | {'Best Yield So Far':>17s} | {'Simple Regret':>13s}")
print("-" * 76)
for run_idx in range(1, 9):
    if run_idx <= 2:
        t_sel, y_sel = float(X_exp[run_idx - 1]), float(y_exp[run_idx - 1])
    else:
        gp = kernels_gp.GaussianProcessRegressor(length_scale=0.25, sigma_f=1.0, sigma_n=1e-5, kernel="matern52").fit(X_exp, y_exp)
        mu, std = gp.predict(T_grid)
        ei = bo_active.expected_improvement(mu, std, y_best=float(np.max(y_exp)), xi=0.005)
        t_sel = float(T_grid[int(np.argmax(ei))])
        y_sel = float(reactor_yield(np.array([t_sel]))[0])
        X_exp = np.append(X_exp, t_sel)
        y_exp = np.append(y_exp, y_sel)
    cur_best = float(np.max(y_exp[:run_idx]))
    print(f"{run_idx:5d} | {t_sel:15.4f} | {y_sel:14.5f} | {cur_best:17.5f} | {y_true_max - cur_best:13.2e}")

regret_ei = y_true_max - float(np.max(y_exp))
X_uniform_grid = np.linspace(0.05, 0.95, 8)
regret_grid = y_true_max - float(np.max(reactor_yield(X_uniform_grid)))
print(f"\n8-Run Expected Improvement Regret = {regret_ei:.2e} vs. 8-Point Uniform Grid Regret = {regret_grid:.2e}")
assert regret_ei < 1e-3 and regret_ei < regret_grid
''',
        "post3_md": r'''**What Demonstration 3 shows.** After two initial runs at the ends, the third run, chosen by the expected improvement, is at $T = 0.529$ and has a yield of $0.9766$, which is $3.6\times 10^{-4}$ below the maximum of the curve. The five further runs are placed elsewhere ($0.39$, $0.66$, $0.58$, $0.47$, $0.27$) and do not improve on it: once the neighbourhood of the maximum is known, the acquisition function spends the remaining budget on reducing the uncertainty elsewhere. Eight equally spaced runs have a regret of $5.2\times 10^{-3}$, fifteen times larger. For a smooth curve in one variable both regrets are small; the advantage of a sequential design grows with the number of variables.

---

## 4. What if: sensitivity to the parameters

What happens on a **multimodal catalytic yield landscape** $f_{\mathrm{multi}}(T) = 0.50\,e^{-60(T-0.08)^2} + Y_B(T)$ that has a deceptive secondary peak near $T = 0.08$ when our initial two runs $X_0 = \{0.05, 0.25\}$ fall on the descending flank of the deceptive local peak? Let us sweep the GP-UCB exploration weight $\kappa \in \{0.0, 0.2, 0.8, 2.0, 4.0\}$ over an 8-step campaign.''',
        "demo4_code": r'''heading("Demonstration 4: Leaving a Local Optimum — GP-UCB kappa Sweep")
def f_multi(T_norm: np.ndarray) -> np.ndarray:
    return 0.50 * np.exp(-60.0 * ((T_norm - 0.08) ** 2)) + reactor_yield(T_norm)

y_multi_max = float(np.max(f_multi(T_grid)))

print(f"{'UCB kappa':>9s} | {'Best T Found':>12s} | {'Best Yield Found':>16s} | {'Simple Regret':>13s} | {'Outcome':>24s}")
print("-" * 86)
best_by_kappa = {}
for kap in [0.0, 0.2, 0.8, 2.0, 4.0]:
    X_u = np.array([0.05, 0.25])
    y_u = f_multi(X_u)
    for _ in range(8):
        gp_u = kernels_gp.GaussianProcessRegressor(length_scale=0.18, sigma_f=1.0, sigma_n=1e-5, kernel="matern52").fit(X_u, y_u)
        mu_u, std_u = gp_u.predict(T_grid)
        ucb_u = bo_active.ucb_acquisition(mu_u, std_u, kappa=kap)
        tn = float(T_grid[int(np.argmax(ucb_u))])
        X_u = np.append(X_u, tn)
        y_u = np.append(y_u, f_multi(np.array([tn]))[0])
    idx_b = int(np.argmax(y_u))
    best_by_kappa[kap] = float(y_u[idx_b])
    reg_k = y_multi_max - best_by_kappa[kap]
    outcome = "stays on the local peak" if best_by_kappa[kap] < 0.70 else "finds the global peak"
    print(f"{kap:9.1f} | {X_u[idx_b]:12.4f} | {best_by_kappa[kap]:16.5f} | {reg_k:13.2e} | {outcome:>24s}")

assert best_by_kappa[0.0] < 0.70 and abs(best_by_kappa[2.0] - y_multi_max) < 5e-3
''',
        "post4_md": r'''**What Demonstration 4 shows.** The curve now has a second, lower peak near $T = 0.08$, and the two initial runs are next to it. With $\kappa = 0$ (the next run is placed where the mean is highest) and with $\kappa = 0.2$, the ten runs stay on the lower peak: the best yield is $0.674$ and the regret $0.30$. With $\kappa \ge 0.8$ the term $\kappa\sigma$ sends runs into the unexplored part and the higher peak is found (a regret of zero means that the best point of the grid was sampled). The value of $\kappa$ at which this happens depends on the problem and is not known in advance.

---

## Inside the algorithm

Below we implement `probability_of_improvement`, `expected_improvement`, and `ucb_acquisition` from scratch in pure NumPy and verify exact agreement ($< 10^{-12}$) against `engml_3_frontier.bo_active`.''',
        "inside_code": r'''heading("Inside the Algorithm: Pure-NumPy Acquisition Functions (PI, EI, UCB) vs. the Library (bo_active)")
mu_vec = np.array([0.45, 0.75, 0.92, 1.10])
std_vec = np.array([0.00, 0.15, 0.25, 0.05])
yb_chk, xi_chk = 0.80, 0.01

# By hand (pure NumPy):
imp = mu_vec - yb_chk - xi_chk
safe_s = np.where(std_vec < 1e-12, 1.0, std_vec)
Z_hand = imp / safe_s
pdf_hand = np.exp(-0.5 * (Z_hand ** 2)) / np.sqrt(2.0 * np.pi)
cdf_hand = 0.5 * (1.0 + np.vectorize(math.erf)(Z_hand / np.sqrt(2.0)))

pi_hand = np.where(std_vec < 1e-12, np.where(imp > 0.0, 1.0, 0.0), cdf_hand)
ei_hand = np.where(std_vec < 1e-12, np.maximum(0.0, imp), imp * cdf_hand + safe_s * pdf_hand)
ucb_hand = mu_vec + 2.0 * std_vec

# Library:
pi_lib = bo_active.probability_of_improvement(mu_vec, std_vec, y_best=yb_chk, xi=xi_chk)
ei_lib = bo_active.expected_improvement(mu_vec, std_vec, y_best=yb_chk, xi=xi_chk)
ucb_lib = bo_active.ucb_acquisition(mu_vec, std_vec, kappa=2.0)

print("by hand (pure NumPy) EI :", np.round(ei_hand, 8))
print("library               EI :", np.round(ei_lib, 8))
print(f"Max diffs: PI = {np.max(np.abs(pi_hand - pi_lib)):.3e} | EI = {np.max(np.abs(ei_hand - ei_lib)):.3e} | UCB = {np.max(np.abs(ucb_hand - ucb_lib)):.3e}")
assert np.max(np.abs(pi_hand - pi_lib)) < 1e-12
assert np.max(np.abs(ei_hand - ei_lib)) < 1e-12
assert np.max(np.abs(ucb_hand - ucb_lib)) < 1e-12
''',
        "ex1_prompt": r'''Compare GP-UCB (`ucb_acquisition(mu, std, kappa=2.0)`) against pure greedy exploitation (`kappa=0.0`) starting from a deceptive local-descending pair $X_0 = \{0.05, 0.25\}$ on the multimodal yield landscape $f_{\mathrm{multi}}(T) = 0.50 e^{-60(T-0.08)^2} + \exp(-2(T-0.628)^2)\sin(\pi T)$, and verify that $\kappa = 2.0$ escapes the local trap at $T = 0.08$ to achieve simple regret $< 5 \times 10^{-3}$ in 8 steps while greedy exploitation remains trapped below $0.70$.''',
        "ex2_prompt": r'''Examine how the probability of improvement stays near the current best point (`probability_of_improvement`) when $\xi = 0.0$ on the multimodal landscape `f_multi` starting from $X_0 = \{0.05, 0.25\}$: verify that over the first 3 sequential experiments, pure $\mathrm{PI}(\xi=0)$ samples repeatedly inside the local basin $T \in [0.05, 0.25]$ ($\max y_{\mathrm{PI}} < 0.70$), whereas 3 steps of GP-UCB ($\kappa = 2.0$) already escape to $T > 0.50$ with yield $> 0.90$.''',
        "ex3_prompt": r'''Implement a function `expected_improvement_with_gradients(mu, sigma, y_best, xi=0.01)` that computes $\mathrm{EI}$ together with its exact partial derivatives $\partial\mathrm{EI}/\partial\mu = \Phi(Z)$ and $\partial\mathrm{EI}/\partial\sigma = \phi(Z)$ (for $\sigma > 0$). Verify both partial derivatives against central finite differences ($\epsilon = 10^{-6}$) to within $10^{-9}$.''',
        "ex1_code": r'''def run_ucb_campaign(kappa_val: float) -> float:
    X_u = np.array([0.05, 0.25])
    y_u = f_multi(X_u)
    for _ in range(8):
        gp = kernels_gp.GaussianProcessRegressor(length_scale=0.18, sigma_f=1.0, sigma_n=1e-5, kernel="matern52").fit(X_u, y_u)
        mu, std = gp.predict(T_grid)
        ucb = bo_active.ucb_acquisition(mu, std, kappa=kappa_val)
        t_next = float(T_grid[int(np.argmax(ucb))])
        X_u = np.append(X_u, t_next)
        y_u = np.append(y_u, f_multi(np.array([t_next]))[0])
    return float(np.max(y_u))

best_explore = run_ucb_campaign(2.0)
best_greedy = run_ucb_campaign(0.0)
print(f"UCB (kappa=2.0) best yield = {best_explore:.5f} | Greedy (kappa=0.0) best yield = {best_greedy:.5f}")
assert abs(best_explore - y_multi_max) < 5e-3 and best_greedy < 0.70
''',
        "ex2_code": r'''X_pi = np.array([0.05, 0.25])
y_pi = f_multi(X_pi)
for _ in range(3):
    gp_p = kernels_gp.GaussianProcessRegressor(length_scale=0.18, sigma_f=1.0, sigma_n=1e-5, kernel="matern52").fit(X_pi, y_pi)
    mu_p5, std_p5 = gp_p.predict(T_grid)
    pi_vals = bo_active.probability_of_improvement(mu_p5, std_p5, y_best=float(np.max(y_pi)), xi=0.0)
    tn_p = float(T_grid[int(np.argmax(pi_vals))])
    X_pi = np.append(X_pi, tn_p)
    y_pi = np.append(y_pi, f_multi(np.array([tn_p]))[0])

print("PI (xi=0.0) first 3 sampled temperatures:", np.round(X_pi, 4))
print(f"PI (xi=0.0) 3-step best yield = {np.max(y_pi):.5f} (stays at the local peak, <= 0.66)")
assert float(np.max(y_pi)) < 0.70 and float(np.max(X_pi)) <= 0.26
''',
        "ex3_code": r'''def expected_improvement_with_gradients(
    mu: np.ndarray, sigma: np.ndarray, y_best: float, xi: float = 0.01
) -> dict:
    m = np.asarray(mu, dtype=float)
    s = np.asarray(sigma, dtype=float)
    imp = m - y_best - xi
    Z = imp / s
    phi_z = np.exp(-0.5 * (Z ** 2)) / np.sqrt(2.0 * np.pi)
    Phi_z = 0.5 * (1.0 + np.vectorize(math.erf)(Z / np.sqrt(2.0)))
    ei = imp * Phi_z + s * phi_z
    return {"ei": ei, "dEI_dmu": Phi_z, "dEI_dsigma": phi_z}

m_t, s_t = np.array([0.65, 0.80, 0.95]), np.array([0.12, 0.25, 0.40])
res_g = expected_improvement_with_gradients(m_t, s_t, y_best=0.78, xi=0.01)
eps_g = 1e-6
fd_mu = (bo_active.expected_improvement(m_t + eps_g, s_t, 0.78, 0.01) - bo_active.expected_improvement(m_t - eps_g, s_t, 0.78, 0.01)) / (2.0 * eps_g)
fd_sig = (bo_active.expected_improvement(m_t, s_t + eps_g, 0.78, 0.01) - bo_active.expected_improvement(m_t, s_t - eps_g, 0.78, 0.01)) / (2.0 * eps_g)

err_g_mu = float(np.max(np.abs(res_g["dEI_dmu"] - fd_mu)))
err_g_sig = float(np.max(np.abs(res_g["dEI_dsigma"] - fd_sig)))
print(f"Max gradient error vs FD: |dEI/dmu| = {err_g_mu:.3e} | |dEI/dsigma| = {err_g_sig:.3e}")
assert err_g_mu < 1e-9 and err_g_sig < 1e-9
''',
        "ex1_exp": r'''The two initial runs are at $T = 0.05$ and $0.25$, on either side of the lower peak. With $\kappa = 0$ the next run is always placed where the posterior mean is highest, which stays near these runs, and the best yield is $0.674$. With $\kappa = 2$ the term $2\sigma(T)$ is largest in the part of the domain that has not been sampled, runs are placed there, and the higher peak is found ($0.977$).''',
        "ex2_exp": r'''With $\xi = 0$ the probability of improvement is close to one wherever the mean is slightly above the best value and the uncertainty is small, that is, right beside a point already measured. The three runs are placed at $T = 0.249$, $0.2535$ and $0.258$, next to the run at $0.25$; the best yield after them is $0.626$, and the higher peak is never approached.''',
        "ex3_takeaway": r'''**Discussion.** When differentiating $\mathrm{EI} = I\,\Phi(Z) + \sigma\,\phi(Z)$ via the chain rule, the terms involving $\Phi'(Z) = \phi(Z)$ and $\phi'(Z) = -Z\,\phi(Z)$ cancel algebraically ($I\,\phi(Z)\frac{\partial Z}{\partial\mu} + \sigma(-Z\phi(Z))\frac{\partial Z}{\partial\mu} = 0$ since $I = \sigma Z$), leaving the simple sensitivities $\partial\mathrm{EI}/\partial\mu = \Phi(Z) > 0$ and $\partial\mathrm{EI}/\partial\sigma = \phi(Z) > 0$.''',
    },
]
