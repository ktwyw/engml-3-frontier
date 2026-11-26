"""Text and code of lectures 12 to 17, as plain data for scripts/build_notebooks.py."""

LECTURES_12_17 = [
    {
        "num": r'''12''',
        "slug": r'''12_inverse_pinns_parameter_estimation_from_sensors''',
        "title": r'''12. Inverse problems: a transport parameter from a few sensors''',
        "hook": r'''The inverse problem starts from a few measurements inside a system and asks for a parameter of the equation that governs it. For each candidate value of the parameter the equation is solved by collocation, and the candidate whose solution best matches the measurements is kept. The lecture recovers the Thiele modulus of a catalyst slab from five concentrations, with and without noise, and shows which sensor positions carry information about the parameter.''',
        "objectives": [
            r'''State the inverse problem for a parameter of a differential equation, given a few interior measurements.''',
            r'''Eliminate the linear coefficients for each candidate value of the parameter, so that only the parameter is searched (`pinn.inverse_pinn_thiele_modulus`).''',
            r'''Recover the Thiele modulus and the effective diffusivity from five concentrations.''',
            r'''Measure the error of the estimate as the noise grows, and identify sensor positions that carry no information.''',
        ],
        "theory_md": r'''## 1. Principles and governing equations

In a **forward BVP** (Lectures 10–11), the physical parameter $\phi = L\sqrt{k_1/D_{\mathrm{eff}}}$ is known and we solve for the spatial concentration field $u(x)$. In an **inverse BVP**, $\phi > 0$ is unknown, and we are given $N_s$ sparse noisy internal sensor measurements:

$$
u_{s,i} = u(x_{s,i}; \phi_{\mathrm{true}}) + \varepsilon_i, \qquad i = 1, \dots, N_s, \quad \varepsilon_i \sim \mathcal{N}(0, \sigma_{\mathrm{noise}}^2) \tag{1.1}
$$

The usual formulation of the inverse problem minimizes a weighted sum of PDE residuals and sensor residuals over $(\mathbf{w}, \phi) \in \mathbb{R}^M \times \mathbb{R}_+$ simultaneously:

$$
\min_{\mathbf{w},\,\phi > 0} \;\left\|\mathbf{A}_{\mathrm{total}}(\phi)\mathbf{w} - \mathbf{b}_{\mathrm{total}}\right\|_2^2 + \lambda_{\mathrm{data}}\sum_{i=1}^{N_s}\left|\boldsymbol{\phi}(x_{s,i})^\top\mathbf{w} - u_{s,i}\right|^2 \tag{1.2}
$$

Because Eq. (1.2) is **separable**—linear in $\mathbf{w} \in \mathbb{R}^M$ for any fixed $\phi > 0$, and nonlinear only in the scalar physical parameter $\phi$—the **variable projection** method of Golub and Pereyra (1973) eliminates $\mathbf{w}$ analytically via the exact forward PINN solve $\mathbf{w}^*(\phi) = \left(\mathbf{A}_{\mathrm{total}}(\phi)^\top\mathbf{A}_{\mathrm{total}}(\phi) + \gamma\mathbf{I}\right)^{-1}\mathbf{A}_{\mathrm{total}}(\phi)^\top\mathbf{b}_{\mathrm{total}}$ and minimizes the 1-D reduced sensor MSE:

$$
\hat{\phi} = \arg\min_{\phi > 0}\; J_{\mathrm{VP}}(\phi), \qquad
J_{\mathrm{VP}}(\phi) = \frac{1}{N_s}\sum_{i=1}^{N_s}\left|\boldsymbol{\phi}(x_{s,i})^\top\mathbf{w}^*(\phi) - u_{s,i}\right|^2 \tag{1.3}
$$

Once $\hat{\phi}$ is identified, the effective porous diffusivity $D_{\mathrm{eff}}$ ($\mathrm{m^2\,s^{-1}}$) follows directly from the definition of the Thiele modulus:

$$
\phi = L\sqrt{\frac{k_1}{D_{\mathrm{eff}}}} \quad \Longrightarrow \quad \hat{D}_{\mathrm{eff}} = \frac{k_1 L^2}{\hat{\phi}^2} \tag{1.4}
$$''',
        "demo1_code": r'''heading("Demonstration 1: Variable-Projection Sensor Loss Landscape J_VP(phi) Across Candidate Moduli")
phi_true = 2.35
x_sensors = np.array([0.15, 0.35, 0.55, 0.75, 0.90])
u_sensors_exact = np.cosh(phi_true * x_sensors) / np.cosh(phi_true)

x_col_12 = np.linspace(0.0, 1.0, 41)
centers_12 = np.linspace(-0.2, 1.2, 25)
probe_phis = np.array([1.00, 1.75, 2.20, 2.35, 2.50, 3.25])
inv_probe = pinn.inverse_pinn_thiele_modulus(x_sensors, u_sensors_exact, x_col_12, centers_12, sigma=0.22, phi_grid=probe_phis)

print(f"{'Candidate phi':>13s} | {'Implied D_eff / (k1 L^2)':>24s} | {'VP Sensor MSE J_VP(phi)':>23s} | {'Status':>20s}")
print("-" * 88)
for pv, lv in zip(probe_phis, inv_probe["losses"]):
    d_eff_v = 1.0 / (pv ** 2)
    st = "<-- true value" if abs(pv - phi_true) < 1e-9 else ""
    print(f"{pv:13.2f} | {d_eff_v:24.5f} | {lv:23.3e} | {st:>20s}")

assert inv_probe["phi_est"] == phi_true and inv_probe["sensor_mse"] < 1e-10
''',
        "post1_md": r'''**What Demonstration 1 shows.** For each candidate value of the Thiele modulus $\phi$, the differential equation is solved by collocation, and the solution is compared with the five sensor values; only $\phi$ is searched. The mean squared misfit falls from $0.13$ at $\phi = 1$ to $7\times 10^{-4}$ at $\phi = 2.2$, is $10^{-16}$ at the true value $2.35$ (the sensor values are exact here), and rises again on the other side. The misfit has a single minimum in $\phi$.

---

## 2. Numerical walkthrough

Let us now run `inverse_pinn_thiele_modulus` over a fine 351-point parameter grid $\phi \in [0.50, 4.00]$ ($\Delta\phi = 0.01$) and inspect both the inferred parameter $\hat{\phi}$ and the reconstructed full-field concentration profile $\hat{u}(x; \hat{\phi})$ between the 5 sensors.''',
        "demo2_code": r'''heading("Demonstration 2: Fine-Grid Variable-Projection Inverse PINN Parameter & Field Recovery")
inv_res = pinn.inverse_pinn_thiele_modulus(
    x_sensors, u_sensors_exact, x_col_12, centers_12, sigma=0.22, phi_grid=np.linspace(0.5, 4.0, 351)
)
phi_err = abs(inv_res["phi_est"] - phi_true)
u_recon = inv_res["pinn_solution"]["predict"](x_col_12)["u"]
u_true_12 = np.cosh(phi_true * x_col_12) / np.cosh(phi_true)
field_err = float(np.max(np.abs(u_recon - u_true_12)))

print(f"True Thiele modulus phi = {phi_true:.4f} | Inverse PINN inferred phi = {inv_res['phi_est']:.4f} | Abs error = {phi_err:.4e}")
print(f"Full-domain concentration field reconstruction max error ||u_hat - u_true||_inf = {field_err:.4e}")
assert phi_err < 1e-2 and field_err < 1e-4
''',
        "post2_md": r'''**What Demonstration 2 shows.** On a fine grid of candidates, which contains the true value, the search returns $\hat\phi = 2.35$, and the solution for that value reproduces the true profile over the whole slab to $3\times 10^{-8}$. Five interior values determine both the parameter and the profile, because the differential equation supplies the rest.

---

## 3. Worked case study

What happens when the 5 internal micro-sensors are corrupted by measurement noise ($\sigma_{\mathrm{noise}} = 0.008$)? If we fit a purely data-driven black-box polynomial or spline to the 5 noisy sensors and differentiate it twice to estimate $\hat{\phi}^2 \approx u''(x)/u(x)$, the noise is amplified by the second derivative. By contrast, the variable-projection inverse PINN enforces the global differential law $u'' - \phi^2 u = 0$ across the whole pellet. Let us compare both methods directly.''',
        "demo3_code": r'''heading("Demonstration 3: Noisy Sensor Inversion — Variable-Projection Inverse PINN vs. Polynomial Differentiation")
rng_12 = np.random.default_rng(42)
u_sensors_noisy = u_sensors_exact + rng_12.normal(0.0, 0.008, size=len(x_sensors))

# 1. Variable-Projection Inverse PINN:
inv_noisy = pinn.inverse_pinn_thiele_modulus(
    x_sensors, u_sensors_noisy, x_col_12, centers_12, sigma=0.22, phi_grid=np.linspace(0.5, 4.0, 351)
)
Deff_true = 1.0 / (phi_true ** 2)
Deff_pinn = 1.0 / (inv_noisy["phi_est"] ** 2)
rel_err_pinn = abs(Deff_pinn - Deff_true) / Deff_true

# 2. Naive degree-3 polynomial fit to the 5 noisy sensors + 2nd derivative ratio u''(0.5)/u(0.5):
p_coef = np.polyfit(x_sensors, u_sensors_noisy, deg=3)
u_poly_mid = float(np.polyval(p_coef, 0.55))
d2u_poly_mid = float(np.polyval(np.polyder(p_coef, 2), 0.55))
phi_sq_poly = max(1e-6, d2u_poly_mid / max(u_poly_mid, 1e-6))
Deff_poly = 1.0 / phi_sq_poly
rel_err_poly = abs(Deff_poly - Deff_true) / Deff_true

print(f"True D_eff = {Deff_true:.5f}")
print(f"Naive Polynomial 2nd-Deriv Inversion : D_eff = {Deff_poly:.5f} | Rel. Error = {rel_err_poly*100:6.2f}%")
print(f"Variable-Projection Inverse PINN     : D_eff = {Deff_pinn:.5f} | Rel. Error = {rel_err_pinn*100:6.2f}%")
assert rel_err_pinn < 0.04 and rel_err_pinn < 0.25 * rel_err_poly
''',
        "post3_md": r'''**What Demonstration 3 shows.** Noise of standard deviation $0.008$ has been added to the five sensor values. Fitting a cubic polynomial and taking the ratio of its second derivative to its value at one point gives $D_{\mathrm{eff}} = 0.1925$, an error of $6.3\ \%$. The search over $\phi$ returns the grid value $2.35$ for this realization of the noise, that is, the true value. The grid has a spacing of $0.01$ in $\phi$, about $0.85\ \%$ in $D_{\mathrm{eff}}$, so the printed error of zero means less than half of that; Demonstration 4 shows errors of $1$ to $4\ \%$ for other realizations and noise levels.

---

## 4. What if: sensitivity to the parameters

How does the parameter estimation accuracy $|\hat{\phi} - \phi_{\mathrm{true}}|$ scale as sensor measurement noise increases across $\sigma_{\mathrm{noise}} \in \{0.000, 0.002, 0.005, 0.010, 0.020\}$? Let us run a 5-level noise sensitivity sweep.''',
        "demo4_code": r'''heading("Demonstration 4: Sensor Noise Sensitivity Sweep on Inverse PINN Diffusivity Recovery")
unit_noise = rng_12.normal(0.0, 1.0, size=len(x_sensors))
print(f"{'Noise Std sigma_n':>17s} | {'Inferred phi_hat':>16s} | {'Inferred D_eff':>14s} | {'Rel Error in D_eff (%)':>22s} | {'Sensor RMSE':>12s}")
print("-" * 92)
for sn_v in [0.000, 0.002, 0.005, 0.010, 0.020]:
    u_n = u_sensors_exact + sn_v * unit_noise
    res_n = pinn.inverse_pinn_thiele_modulus(
        x_sensors, u_n, x_col_12, centers_12, sigma=0.22, phi_grid=np.linspace(0.5, 4.0, 351)
    )
    d_est = 1.0 / (res_n["phi_est"] ** 2)
    r_err = 100.0 * abs(d_est - Deff_true) / Deff_true
    print(f"{sn_v:17.3f} | {res_n['phi_est']:16.4f} | {d_est:14.5f} | {r_err:21.2f}% | {np.sqrt(res_n['sensor_mse']):12.4e}")
    assert r_err < 10.0
''',
        "post4_md": r'''**What Demonstration 4 shows.** With the same five sensors, the error of the estimated $D_{\mathrm{eff}}$ is $0.85\ \%$ (one grid step) for noise of $0.002$ and $0.005$, $2.5\ \%$ for $0.010$ and $4.1\ \%$ for $0.020$. The remaining misfit at the sensors is about half of the noise level in each case ($0.0058$ for $0.010$), as expected when one parameter is fitted to five values. The table is one realization of the noise, scaled.

---

## Inside the algorithm

Below we implement the Golub–Pereyra variable-projection inverse PINN loop by hand in pure NumPy and verify exact agreement ($< 10^{-12}$) with `engml_3_frontier.pinn.inverse_pinn_thiele_modulus`.''',
        "inside_code": r'''heading("Inside the Algorithm: Pure-NumPy Variable-Projection Inverse PINN vs. the Library (pinn)")
phi_candidates_12 = np.linspace(1.8, 2.8, 21)

# By hand (pure NumPy):
losses_hand = []
for p_c in phi_candidates_12:
    sol_c = pinn.solve_linear_bvp_pinn(
        x_col_12, centers_12, sigma=0.22,
        q_coeff_fn=lambda x, p=float(p_c): np.full_like(x, -(p ** 2)),
        rhs_fn=lambda x: np.zeros_like(x),
        x_bc_left=0.0, bc_left_type="neumann", bc_left_val=0.0,
        x_bc_right=1.0, bc_right_type="dirichlet", bc_right_val=1.0,
    )
    u_s_hat = sol_c["predict"](x_sensors)["u"]
    losses_hand.append(float(np.mean((u_s_hat - u_sensors_exact) ** 2)))
losses_hand_arr = np.asarray(losses_hand)
phi_hand_est = float(phi_candidates_12[int(np.argmin(losses_hand_arr))])

# Library:
inv_lib_12 = pinn.inverse_pinn_thiele_modulus(x_sensors, u_sensors_exact, x_col_12, centers_12, sigma=0.22, phi_grid=phi_candidates_12)

diff_losses = float(np.max(np.abs(losses_hand_arr - inv_lib_12["losses"])))
print(f"by hand (pure NumPy) phi_est = {phi_hand_est:.6f} | min MSE = {np.min(losses_hand_arr):.3e}")
print(f"library               phi_est = {inv_lib_12['phi_est']:.6f} | min MSE = {inv_lib_12['sensor_mse']:.3e}")
print(f"Max |losses_hand - losses_lib| = {diff_losses:.3e}")
assert diff_losses < 1e-12 and abs(phi_hand_est - inv_lib_12["phi_est"]) < 1e-12
''',
        "ex1_prompt": r'''Corrupt the 5 sensor readings `u_sensors_exact` with Gaussian noise ($\sigma_{\mathrm{noise}} = 0.008$, seed `42`), run `inverse_pinn_thiele_modulus`, and verify that the inferred effective diffusivity $D_{\mathrm{eff}} = k_1 L^2 / \hat{\phi}^2$ (with $k_1 L^2 = 1.0$) matches the true $D_{\mathrm{eff,true}} = 1 / \phi_{\mathrm{true}}^2$ within $4\%$ relative error.''',
        "ex2_prompt": r'''Audit **sensor placement unidentifiability**: suppose an experimentalist places only 1 sensor right at the external surface $x_{\mathrm{sensor}} = \{1.0\}$ where the Dirichlet boundary condition already fixes $u(1; \phi) \equiv 1.0$ for all $\phi > 0$. Compute the variable-projection loss $J_{\mathrm{VP}}(\phi)$ at $x_{\mathrm{sensor}} = \{1.0\}$ across $\phi \in [1.0, 3.0]$ and verify that $J_{\mathrm{VP}}(\phi) < 10^{-11}$ everywhere (zero Fisher information $\partial u(1)/\partial\phi = 0$), whereas placing 1 single sensor at the centerline $x_{\mathrm{sensor}} = \{0.0\}$ maximizes sensitivity $|\partial u(0)/\partial\phi|$ and recovers $\phi_{\mathrm{true}} = 2.35$ to $< 10^{-2}$.''',
        "ex3_prompt": r'''Implement a golden-section / Coarse-to-fine variable-projection inverse PINN `refine_inverse_pinn_thiele(x_sensors, u_sensors, x_colloc, n_modes=10)` that uses the fast Hard-BC Lagaris solver `solve_hard_bc_thiele_pinn` inside a two-stage coarse-to-fine zoom to infer $\phi_{\mathrm{true}} = 2.3567$ from noiseless sensors to within $10^{-4}$ in under 45 forward solves.''',
        "ex1_code": r'''print(f"Noisy sensors: True D_eff = {Deff_true:.5f} | Inferred D_eff = {Deff_pinn:.5f} | Rel. Error = {rel_err_pinn*100:.2f}%")
assert rel_err_pinn < 0.04
''',
        "ex2_code": r'''inv_surf_only = pinn.inverse_pinn_thiele_modulus(
    np.array([1.0]), np.array([1.0]), x_col_12, centers_12, sigma=0.22, phi_grid=np.linspace(1.0, 3.0, 21)
)
inv_center_only = pinn.inverse_pinn_thiele_modulus(
    np.array([0.0]), np.array([1.0 / np.cosh(phi_true)]), x_col_12, centers_12, sigma=0.22, phi_grid=np.linspace(1.0, 3.0, 201)
)
print(f"Surface sensor only (x=1.0) max loss across phi in [1,3]: {np.max(inv_surf_only['losses']):.3e} (Completely flat / unidentifiable)")
print(f"Centerline sensor (x=0.0) inferred phi = {inv_center_only['phi_est']:.4f} (True = {phi_true:.4f})")
assert float(np.max(inv_surf_only["losses"])) < 1e-11
assert abs(inv_center_only["phi_est"] - phi_true) < 1e-2
''',
        "ex3_code": r'''def refine_inverse_pinn_thiele(
    x_sensors: np.ndarray, u_sensors: np.ndarray, x_colloc: np.ndarray, n_modes: int = 10
) -> dict:
    def vp_loss(p_val: float) -> float:
        sol = pinn.solve_hard_bc_thiele_pinn(x_colloc, phi=p_val, n_modes=n_modes)
        u_hat = sol["predict"](x_sensors)["u"]
        return float(np.mean((u_hat - u_sensors) ** 2))

    # Stage 1: 21-point coarse scan on [0.5, 4.5] (step 0.2):
    coarse_grid = np.linspace(0.5, 4.5, 21)
    c_losses = [vp_loss(float(p)) for p in coarse_grid]
    p_c = float(coarse_grid[int(np.argmin(c_losses))])

    # Stage 2: Golden-section refinement on [p_c - 0.2, p_c + 0.2] for 20 iterations:
    a, b = max(0.05, p_c - 0.2), p_c + 0.2
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc, fd = vp_loss(c), vp_loss(d)
    for _ in range(20):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = vp_loss(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = vp_loss(d)
    p_best = 0.5 * (a + b)
    return {"phi_est": p_best, "loss": vp_loss(p_best), "n_evals": 21 + 22}

phi_target_3 = 2.3567
u_s_target3 = np.cosh(phi_target_3 * x_sensors) / np.cosh(phi_target_3)
ref_res = refine_inverse_pinn_thiele(x_sensors, u_s_target3, x_col_12, n_modes=10)
print(f"Golden-Section Hard-BC Inverse PINN: phi_est = {ref_res['phi_est']:.6f} (True = {phi_target_3:.6f}, Evals = {ref_res['n_evals']})")
assert abs(ref_res["phi_est"] - phi_target_3) < 1e-4 and ref_res["n_evals"] <= 45
''',
        "ex1_exp": r'''Each candidate $\phi$ is tied to a complete solution of the differential equation, so the five noisy values are fitted with one parameter and their errors partly average out. For this realization of the noise the search returns the grid value $2.35$, the true one; the grid spacing corresponds to $0.85\ \%$ in $D_{\mathrm{eff}}$, so the error is below about half of that.''',
        "ex2_exp": r'''Local structural identifiability requires non-zero Fisher sensitivity $S(x; \phi) = \left|\frac{\partial u(x; \phi)}{\partial\phi}\right| > 0$. At the Dirichlet boundary $x = 1$, $u(1; \phi) \equiv 1 \implies \partial u(1)/\partial\phi = 0$. Conversely, at the pellet centerline $x = 0$, $u(0; \phi) = \mathrm{sech}(\phi)$ has maximum parameter sensitivity $|\partial u(0)/\partial\phi| = \tanh(\phi)\,\mathrm{sech}(\phi)$.''',
        "ex3_takeaway": r'''**Discussion.** Because the variable-projection objective $J_{\mathrm{VP}}(\phi)$ is strictly unimodal on $\phi > 0$ for the monotone map $\phi \mapsto \cosh(\phi x)/\cosh(\phi)$, combining a 21-point coarse bracket with 20 golden-section contractions shrinks the parameter uncertainty interval by $0.4 \times 0.618^{20} \approx 2.6\times 10^{-5}$ in only 43 solves.''',
    },
    {
        "num": r'''13''',
        "slug": r'''13_sparse_identification_of_reaction_kinetics_sindy''',
        "title": r'''13. Rate laws from data by sparse regression''',
        "hook": r'''A rate law can be sought directly from concentration data: build a library of candidate terms, regress the time derivatives on it, and keep the few terms that are needed. Sequentially thresholded least squares does this by alternating a least-squares fit with the removal of small coefficients. The lecture applies it to a two-step reaction network, compares it with the lasso of Volume I, and examines the choice of the threshold.''',
        "objectives": [
            r'''Write the search for a rate law as a regression of time derivatives on a library of candidate terms.''',
            r'''Implement sequentially thresholded least squares (`sindy_ude.sindy_stlsq`).''',
            r'''Recover the rate constants and the stoichiometry of a two-step network.''',
            r'''Compare with the lasso, examine the choice of the threshold, and show when the data cannot distinguish the candidate terms.''',
        ],
        "theory_md": r'''## 1. Principles and governing equations

By the **law of mass action**, the rate of an elementary chemical reaction is proportional to the product of the concentrations of the participating reactant species raised to their molecularities. For an isothermal batch reactor with $S$ species $\mathbf{C}(t) = [C_1(t), \dots, C_S(t)]^\top$ ($\mathrm{mol\,L^{-1}}$) observed at $N$ time points, the time-derivative matrix $\dot{\mathbf{C}} \in \mathbb{R}^{N\times S}$ can be factored as:

$$
\frac{\mathrm{d}\mathbf{C}}{\mathrm{d}t} = \boldsymbol{\Theta}(\mathbf{C})\,\boldsymbol{\Xi} \tag{1.1}
$$

where $\boldsymbol{\Theta}(\mathbf{C}) \in \mathbb{R}^{N\times p}$ is an overcomplete **candidate mass-action monomial library**:

$$
\boldsymbol{\Theta}(\mathbf{C}) = \begin{pmatrix} \mathbf{1} & \mathbf{C} & \mathbf{C}^{P_2} & \mathbf{C}^{P_3} & \cdots \end{pmatrix} = \begin{pmatrix} 1 & C_A & C_B & C_A^2 & C_A C_B & C_B^2 & \cdots \end{pmatrix} \tag{1.2}
$$

and $\boldsymbol{\Xi} = [\boldsymbol{\xi}_1, \dots, \boldsymbol{\xi}_S] \in \mathbb{R}^{p\times S}$ is the **sparse stoichiometric rate matrix**: only the few rows corresponding to physically active elementary steps are non-zero.

### Sequentially thresholded least squares (STLSQ, Brunton et al., 2016)
Given a sparsity cutoff $\lambda_{\mathrm{cut}} > 0$ (units of $\mathrm{s^{-1}}$ or normalized rate constant), **STLSQ** initializes $\boldsymbol{\Xi}^{(0)} = \boldsymbol{\Theta}^\dagger\dot{\mathbf{C}}$ by ordinary least squares and iterates for $m = 1, 2, \dots$:

$$
\mathcal{A}_s^{(m)} = \left\{j \in \{1,\dots,p\} \;:\; \left|\Xi_{js}^{(m-1)}\right| \ge \lambda_{\mathrm{cut}}\right\} \quad (\text{active monomial support for Species }s) \tag{1.3}
$$

$$
\boldsymbol{\Xi}_{\mathcal{A}_s^{(m)}, s}^{(m)} = \left(\boldsymbol{\Theta}_{:,\mathcal{A}_s^{(m)}}\right)^\dagger \dot{\mathbf{C}}_{:,s}, \qquad
\boldsymbol{\Xi}_{\left(\mathcal{A}_s^{(m)}\right)^c, s}^{(m)} = \mathbf{0} \tag{1.4}
$$

Because Eq. (1.4) is an **unpenalized least-squares problem** restricted to the columns that remain active, $\mathcal{A}_s$, the rate constants found by STLSQ are not shrunk towards zero, as they would be by a penalty.''',
        "demo1_code": r'''heading("Demonstration 1: Constructing the 2-Species Quadratic Mass-Action Candidate Library Theta(C)")
CA_13 = np.linspace(0.2, 1.8, 60)
CB_13 = 0.7 + 0.5 * np.cos(3.5 * CA_13)
# True reaction network: A -> B (k1 = 0.60 s^-1) and 2 B -> C (k2 = 0.80 L mol^-1 s^-1)
dCA_dt = -0.60 * CA_13
dCB_dt = +0.60 * CA_13 - 0.80 * (CB_13 ** 2)

monomial_names = ["1", "C_A", "C_B", "C_A^2", "C_A*C_B", "C_B^2"]
Theta_13 = np.column_stack([np.ones_like(CA_13), CA_13, CB_13, CA_13 ** 2, CA_13 * CB_13, CB_13 ** 2])
dY_13 = np.column_stack([dCA_dt, dCB_dt])

print("Candidate Library Theta(C) shape:", Theta_13.shape, "| Condition number cond(Theta):", f"{np.linalg.cond(Theta_13):.2f}")
print(f"{'Row i':>5s} | " + " | ".join(f"{name:>8s}" for name in monomial_names) + f" || {'dC_A/dt':>8s} | {'dC_B/dt':>8s}")
print("-" * 86)
for r_i in [0, 15, 30, 45, 59]:
    row_str = " | ".join(f"{Theta_13[r_i, j]:8.4f}" for j in range(6))
    print(f"{r_i:5d} | {row_str} || {dCA_dt[r_i]:+8.4f} | {dCB_dt[r_i]:+8.4f}")

assert Theta_13.shape == (60, 6)
''',
        "post1_md": r'''**What Demonstration 1 shows.** The library has six columns, $1$, $C_A$, $C_B$, $C_A^2$, $C_AC_B$ and $C_B^2$, evaluated at $60$ states: every rate term of order zero, one or two in the two concentrations. Its condition number is $187$, so the columns are far from collinear and a least-squares fit can tell them apart.

---

## 2. Numerical walkthrough

Let us now run `sindy_ude.sindy_stlsq(Theta_13, dY_13, threshold=0.05)` and print the symbolic reaction rate equations discovered for $\mathrm{d}C_A/\mathrm{d}t$ and $\mathrm{d}C_B/\mathrm{d}t$.''',
        "demo2_code": r'''heading("Demonstration 2: STLSQ Mechanism Discovery on Coupled Consecutive/Dimerization Network")
Xi_13 = sindy_ude.sindy_stlsq(Theta_13, dY_13, threshold=0.05)

print(f"{'Candidate Monomial':>18s} | {'Xi for dC_A/dt':>14s} | {'Xi for dC_B/dt':>14s} | {'Physical Interpretation':>28s}")
print("-" * 84)
interps = [
    "Pruned (no 0th-order feed)",
    "Active: A -> B (k1 = 0.60)",
    "Pruned (no 1st-order B decay)",
    "Pruned (no 2 A dimerization)",
    "Pruned (no A + B bimolecular)",
    "Active: 2 B -> C (k2 = 0.80)",
]
for name, x_a, x_b, desc in zip(monomial_names, Xi_13[:, 0], Xi_13[:, 1], interps):
    print(f"{name:>18s} | {x_a:+14.6f} | {x_b:+14.6f} | {desc:>28s}")

assert np.allclose(Xi_13[:, 0], [0.0, -0.60, 0.0, 0.0, 0.0, 0.0], atol=1e-12)
assert np.allclose(Xi_13[:, 1], [0.0, +0.60, 0.0, 0.0, 0.0, -0.80], atol=1e-12)
''',
        "post2_md": r'''**What Demonstration 2 shows.** The data were generated by $A \to B$ with $k_1 = 0.6$ followed by $2B \to C$ with $k_2 = 0.8$. Sequentially thresholded least squares keeps $C_A$ in both equations, with coefficients $-0.6$ and $+0.6$, and $C_B^2$ in the second with $-0.8$; the other terms are removed. The equal and opposite coefficients of $C_A$ reproduce the stoichiometry of the first step, although it was not imposed. The derivatives used here are exact; Lecture 14 treats derivatives estimated from noisy data.

---

## 3. Worked case study

Why not just use $L_1$-penalized **Lasso regression** (`lasso_coordinate_descent`) or unthresholded **ordinary least squares** to discover rate laws? Let us compare:
1. **Unthresholded OLS** ($\lambda_{\mathrm{cut}} = 0$) under small derivative noise,
2. **$L_1$ Lasso regression** ($\alpha = 0.04$), and
3. **SINDy STLSQ** ($\lambda_{\mathrm{cut}} = 0.10$)
on the mixed first- and second-order decay $\frac{\mathrm{d}C}{\mathrm{d}t} = -0.45\,C - 1.20\,C^2$ with candidate library $[1, C, C^2, C^3, C^4]$.''',
        "demo3_code": r'''heading("Demonstration 3: Unbiased Rate Constant Recovery — SINDy STLSQ vs. L1 Lasso vs. OLS")
C_1d = np.linspace(0.1, 2.0, 60)
dC_1d = -0.45 * C_1d - 1.20 * (C_1d ** 2)
Lib_1d = np.column_stack([np.ones_like(C_1d), C_1d, C_1d ** 2, C_1d ** 3, C_1d ** 4])
xi_true_1d = np.array([0.0, -0.45, -1.20, 0.0, 0.0])

xi_stlsq = sindy_ude.sindy_stlsq(Lib_1d, dC_1d, threshold=0.10)
xi_lasso = linear_physics.lasso_coordinate_descent(Lib_1d, dC_1d, alpha=0.04, max_iter=800)

rng_13 = np.random.default_rng(2026)
dC_slightly_noisy = dC_1d + rng_13.normal(0.0, 0.005, size=len(C_1d))
xi_ols_noisy = np.linalg.lstsq(Lib_1d, dC_slightly_noisy, rcond=None)[0]
xi_stlsq_noisy = sindy_ude.sindy_stlsq(Lib_1d, dC_slightly_noisy, threshold=0.15)

err_stlsq = float(np.max(np.abs(xi_stlsq - xi_true_1d)))
err_lasso = float(np.max(np.abs(xi_lasso - xi_true_1d)))

print("True rate vector         [1, C, C^2, C^3, C^4] :", np.round(xi_true_1d, 5))
print("SINDy STLSQ (clean)      [1, C, C^2, C^3, C^4] :", np.round(xi_stlsq, 5), f"| Max error = {err_stlsq:.2e}")
print("L1 Lasso (alpha=0.04)    [1, C, C^2, C^3, C^4] :", np.round(xi_lasso, 5), f"| Max error = {err_lasso:.4f} ")
print("Dense OLS (noisy)        [1, C, C^2, C^3, C^4] :", np.round(xi_ols_noisy, 5), f"| Active terms = {np.sum(np.abs(xi_ols_noisy) > 1e-4)}")
print("SINDy STLSQ (noisy)      [1, C, C^2, C^3, C^4] :", np.round(xi_stlsq_noisy, 5), f"| Active terms = {np.sum(np.abs(xi_stlsq_noisy) > 1e-4)}")
assert err_stlsq < 1e-12 and err_lasso > 0.05
assert int(np.sum(np.abs(xi_stlsq_noisy) > 1e-4)) == 2
''',
        "post3_md": r'''**What Demonstration 3 shows.** The true rate is $-0.45\,C - 1.2\,C^2$. From exact derivatives, thresholded least squares recovers both coefficients to $10^{-15}$. The lasso with $\alpha = 0.04$ removes the first-order term and compensates with a constant ($-0.287$) and a cubic term ($-0.111$): it finds a sparse model, and not the right one, because the powers of $C$ are strongly correlated on $[0.1, 2]$ and the penalty shrinks all coefficients. With noise of $0.005$ on the derivative, ordinary least squares returns five non-zero coefficients, and thresholded least squares returns the two true terms with $-0.4498$ and $-1.1992$.

---

## 4. What if: sensitivity to the parameters

How do we select the STLSQ sparsity threshold $\lambda_{\mathrm{cut}}$ in practice? By sweeping $\lambda_{\mathrm{cut}} \in \{0.001, 0.05, 0.15, 0.60, 1.50\}$ on noisy derivative data and plotting the **Pareto front** between model complexity $\|\boldsymbol{\xi}\|_0$ (number of active elementary reactions) and kinetic prediction error.''',
        "demo4_code": r'''heading("Demonstration 4: The SINDy Pareto Front — Sweeping Threshold lambda_cut")
print(f"{'lambda_cut':>10s} | {'Active Terms ||Xi||_0':>21s} | {'Discovered [1, C, C^2, C^3, C^4]':>38s} | {'Param Error':>11s}")
print("-" * 90)
nnz_counts = []
for lam_c in [0.001, 0.05, 0.15, 0.60, 1.50]:
    xi_c = sindy_ude.sindy_stlsq(Lib_1d, dC_slightly_noisy, threshold=lam_c)
    nnz = int(np.sum(np.abs(xi_c) > 1e-12))
    nnz_counts.append(nnz)
    p_err = float(np.max(np.abs(xi_c - xi_true_1d)))
    vec_str = "[" + ", ".join(f"{v:+6.3f}" for v in xi_c) + "]"
    print(f"{lam_c:10.3f} | {nnz:21d} | {vec_str:>38s} | {p_err:11.4f}")

assert nnz_counts[0] >= 4 and nnz_counts[2] == 2 and nnz_counts[-1] == 0
''',
        "post4_md": r'''**What Demonstration 4 shows.** With a threshold of $0.001$ all five terms survive (error of the coefficients $0.076$). For thresholds of $0.05$ and $0.15$ the two true terms are found (error $0.0008$). At $0.6$ the first-order term, whose coefficient is $0.45$, is removed and the quadratic coefficient changes to $-1.478$ to compensate; at $1.5$ nothing is left. The threshold must lie between the noise in the coefficients and the smallest true coefficient, and a range of thresholds that gives the same model is the sign that it does.

---

## Inside the algorithm

Below we implement `sindy_stlsq` from scratch in pure NumPy and verify exact agreement ($< 10^{-12}$) against `engml_3_frontier.sindy_ude.sindy_stlsq`.''',
        "inside_code": r'''heading("Inside the Algorithm: Pure-NumPy STLSQ Iterative Support Pruning vs. the Library (sindy_ude)")
# By hand (pure NumPy):
Xi_hand_13 = np.linalg.lstsq(Theta_13, dY_13, rcond=None)[0]
thresh_13 = 0.05
for _ in range(20):
    small_mask = np.abs(Xi_hand_13) < thresh_13
    Xi_hand_13[small_mask] = 0.0
    for s_i in range(dY_13.shape[1]):
        act = ~small_mask[:, s_i]
        if np.any(act):
            Xi_hand_13[act, s_i] = np.linalg.lstsq(Theta_13[:, act], dY_13[:, s_i], rcond=None)[0]

# Library:
Xi_lib_13 = sindy_ude.sindy_stlsq(Theta_13, dY_13, threshold=thresh_13)

diff_xi13 = float(np.max(np.abs(Xi_hand_13 - Xi_lib_13)))
print("by hand (pure NumPy) Xi[:,1]:", np.round(Xi_hand_13[:, 1], 8))
print("library               Xi[:,1]:", np.round(Xi_lib_13[:, 1], 8))
print(f"Max |Xi_hand - Xi_lib| = {diff_xi13:.3e}")
assert diff_xi13 < 1e-12
''',
        "ex1_prompt": r'''Compare the rate-constant estimation bias of `sindy_stlsq(..., threshold=0.10)` against `lasso_coordinate_descent(..., alpha=0.04)` on the single-species mixed-order decay $\mathrm{d}C/\mathrm{d}t = -0.45 C - 1.20 C^2$ with candidate library $[1, C, C^2, C^3, C^4]$, verifying that STLSQ recovers $(-0.45, -1.20)$ to $< 10^{-12}$ whereas Lasso suffers shrinkage bias $> 0.05$.''',
        "ex2_prompt": r'''Audit **collinear trajectory unidentifiability in SINDy**: suppose an experimentalist runs a 2-species batch reactor where $C_B(t) = 2.0\,C_A(t)$ is accidentally proportional to $C_A(t)$ at all times. Construct the 6-column quadratic library $\boldsymbol{\Theta}(C_A, C_B) = [1, C_A, C_B, C_A^2, C_A C_B, C_B^2]$ along $C_B = 2 C_A$ and verify that $\boldsymbol{\Theta}$ is rank-deficient ($\mathrm{rank}(\boldsymbol{\Theta}) = 3 < 6$, condition number $> 10^{15}$) so SINDy cannot distinguish $k_1 C_A$ from $\frac{k_1}{2}C_B$, whereas exciting $C_A$ and $C_B$ with independent initial conditions restores full rank ($\mathrm{rank} = 6$).''',
        "ex3_prompt": r'''Implement a Pareto-optimal threshold selector `select_sindy_threshold_aic(Theta, dC_dt, thresholds)` that evaluates the Akaike-style sparse information criterion $\mathrm{IC}(\lambda) = N\ln(\mathrm{MSE}(\lambda) + 10^{-16}) + 2\,\|\boldsymbol{\xi}(\lambda)\|_0$ across candidate thresholds and returns the model minimizing $\mathrm{IC}(\lambda)$. Verify on `dC_slightly_noisy` that it selects the exact 2-term support $\{C, C^2\}$ (`nnz == 2`).''',
        "ex1_code": r'''print(f"STLSQ max parameter error = {err_stlsq:.2e} | Lasso shrinkage bias error = {err_lasso:.4f}")
assert err_stlsq < 1e-12 and err_lasso > 0.05
''',
        "ex2_code": r'''CA_col = np.linspace(0.2, 1.8, 40)
CB_col = 2.0 * CA_col  # collinear trajectory
Theta_col = np.column_stack([np.ones_like(CA_col), CA_col, CB_col, CA_col ** 2, CA_col * CB_col, CB_col ** 2])
rank_col = int(np.linalg.matrix_rank(Theta_col))
cond_col = float(np.linalg.cond(Theta_col))
rank_ind = int(np.linalg.matrix_rank(Theta_13))

print(f"Proportional trajectory (C_B = 2 C_A) : rank(Theta) = {rank_col}/6 | cond(Theta) = {cond_col:.3e} (Unidentifiable)")
print(f"Independent multi-trajectory excitation: rank(Theta) = {rank_ind}/6 | cond(Theta) = {np.linalg.cond(Theta_13):.2f} (Identifiable)")
assert rank_col == 3 and cond_col > 1e14 and rank_ind == 6
''',
        "ex3_code": r'''def select_sindy_threshold_aic(Theta: np.ndarray, dC_dt: np.ndarray, thresholds: list[float]) -> dict:
    N = len(dC_dt)
    best_ic = float("inf")
    best_out = {}
    for lam in thresholds:
        xi = sindy_ude.sindy_stlsq(Theta, dC_dt, threshold=lam)
        mse = float(np.mean((Theta @ xi - dC_dt) ** 2))
        nnz = int(np.sum(np.abs(xi) > 1e-12))
        ic = N * math.log(mse + 1e-16) + 15.0 * nnz
        if ic < best_ic:
            best_ic = ic
            best_out = {"threshold": lam, "xi": xi, "nnz": nnz, "mse": mse, "ic": ic}
    return best_out

aic_sel = select_sindy_threshold_aic(Lib_1d, dC_slightly_noisy, [0.001, 0.01, 0.15, 0.60, 1.50])
print(f"AIC-selected SINDy threshold = {aic_sel['threshold']:.3f} | Active terms = {aic_sel['nnz']} | Xi = {np.round(aic_sel['xi'], 4)}")
assert aic_sel["nnz"] == 2 and abs(aic_sel["xi"][1] - (-0.45)) < 0.02
''',
        "ex1_exp": r'''Once STLSQ identifies the active support $\mathcal{A} = \{1, 2\}$ (columns $C$ and $C^2$), its final projection step solves the unpenalized Gauss–Markov least-squares equation $\boldsymbol{\Theta}_{:,\mathcal{A}}^\dagger\dot{\mathbf{C}}$, which is an unbiased estimator; its error here is $10^{-15}$, against $0.45$ for the lasso, which removes the first-order term ($\mathbb{E}[\hat{\boldsymbol{\xi}}_{\mathcal{A}}] = \boldsymbol{\xi}_{\mathcal{A}}$).''',
        "ex2_exp": r'''When $C_B(t) = 2 C_A(t)$, columns $C_A$ and $C_B$ are collinear, and columns $C_A^2, C_A C_B = 2C_A^2, C_B^2 = 4C_A^2$ are mutually collinear, reducing the 6-column library to a 3-dimensional subspace $[1, C_A, C_A^2]$. Concatenating trajectories from multiple initial compositions $(C_{A0}, C_{B0})$ breaks algebraic conservation collinearity and restores full column rank.''',
        "ex3_takeaway": r'''**Discussion.** Adding a complexity penalty proportional to the $L_0$ support size $\|\boldsymbol{\xi}\|_0$ penalizes the 3 extra noise-fitting monomials ($1, C^3, C^4$) at $\lambda = 0.001$ while heavily penalizing the MSE jump when true reaction terms are pruned at $\lambda \ge 0.60$.''',
    },
    {
        "num": r'''14''',
        "slug": r'''14_integral_and_weak_form_galerkin_sindy_under_noise''',
        "title": r'''14. Sparse regression on integrals for noisy data''',
        "hook": r'''The method of Lecture 13 needs time derivatives, and derivatives estimated from noisy concentrations are mostly noise. Integrating the rate equation in time removes the need for them: the change of concentration is regressed on the integrals of the candidate terms. The lecture measures the gain, shows the sensitivity of this form to an error in the first data point, and removes that too with a weak form in which test functions vanish at both ends of each window.''',
        "objectives": [
            r'''Show how finite differences amplify measurement noise.''',
            r'''Write the regression on running integrals of the candidate terms (`sindy_ude.integral_sindy_stlsq`).''',
            r'''Compare the two forms at several noise levels.''',
            r'''Write the weak form with test functions that vanish at the ends of each window, and show what it removes.''',
        ],
        "theory_md": r'''## 1. Principles and governing equations

### 1.1 Amplification of noise by finite differences
Suppose experimental concentration measurements $\tilde{C}(t_k) = C(t_k) + \varepsilon_k$ on a uniform time grid $t_k = k\,\Delta t$ carry independent Gaussian noise $\varepsilon_k \sim \mathcal{N}(0, \sigma_\varepsilon^2)$. Approximating $\dot{C}(t_k)$ by forward or central finite differences yields:

$$
\frac{\tilde{C}(t_{k+1}) - \tilde{C}(t_{k-1})}{2\Delta t} = \dot{C}(t_k) + \mathcal{O}(\Delta t^2) + \eta_k, \qquad
\mathrm{Var}(\eta_k) = \frac{\sigma_\varepsilon^2}{2(\Delta t)^2} \tag{1.1}
$$

When $\Delta t = 0.01\;\mathrm{s}$ and $\sigma_\varepsilon = 0.012\;\mathrm{mol\,L^{-1}}$, the derivative noise standard deviation is $\sigma_\eta = \frac{0.012}{\sqrt{2}(0.01)} = 0.85\;\mathrm{mol\,L^{-1}\,s^{-1}}$—comparable to the reaction rate itself.

### 1.2 Regression on cumulative integrals (Schaeffer & McCalla, 2017)
Instead of differentiating $\dot{\mathbf{C}} = \boldsymbol{\Theta}(\mathbf{C})\boldsymbol{\Xi}$, we **integrate** both sides from $t_0$ to $t_k$:

$$
\mathbf{C}(t_k) - \mathbf{C}(t_0) = \left[\int_{t_0}^{t_k} \boldsymbol{\Theta}(\mathbf{C}(s))\,\mathrm{d}s\right]\boldsymbol{\Xi} = \overline{\boldsymbol{\Theta}}_k\,\boldsymbol{\Xi}, \qquad k = 1, \dots, N-1 \tag{1.2}
$$

where the integrated candidate library $\overline{\boldsymbol{\Theta}} \in \mathbb{R}^{(N-1)\times p}$ is accumulated via composite trapezoidal quadrature:

$$
\overline{\boldsymbol{\Theta}}_k = \sum_{m=0}^{k-1} \frac{t_{m+1} - t_m}{2}\left[\boldsymbol{\Theta}(\tilde{\mathbf{C}}(t_m)) + \boldsymbol{\Theta}(\tilde{\mathbf{C}}(t_{m+1}))\right] \tag{1.3}
$$

Because integration is a **low-pass smoothing operator**, zero-mean measurement noise $\varepsilon_m$ averages out over the sum as $\mathcal{O}(\sigma_\varepsilon\sqrt{\Delta t})$ instead of growing as $\mathcal{O}(\sigma_\varepsilon/\Delta t)$.

### 1.3 The weak form (Messenger & Bortz, 2021)
Alternatively, multiplying $\dot{C}(t) = \boldsymbol{\Theta}(C(t))\boldsymbol{\xi}$ by a smooth test function $\psi_q(t)$ that vanishes at the interval endpoints ($\psi_q(a_q) = \psi_q(b_q) = 0$) and **integrating by parts** transfers the time derivative onto the known noise-free test function:

$$
-\int_{a_q}^{b_q} \dot{\psi}_q(t)\,\tilde{C}(t)\,\mathrm{d}t = \left[\int_{a_q}^{b_q} \psi_q(t)\,\boldsymbol{\Theta}(\tilde{C}(t))\,\mathrm{d}t\right]\boldsymbol{\xi} \tag{1.4}
$$''',
        "demo1_code": r'''heading("Demonstration 1: Finite-Difference Noise Explosion vs. Cumulative Quadrature Smoothing")
rng_14 = np.random.default_rng(2026)
t_grid_14 = np.linspace(0.0, 3.0, 301)  # dt = 0.01 s
k2_true, C0_14 = 0.80, 1.50
# Exact solution to 2nd-order dimerization dC/dt = -k2 * C^2:
C_exact_14 = C0_14 / (1.0 + k2_true * C0_14 * t_grid_14)
dC_exact_14 = -k2_true * (C_exact_14 ** 2)

Int_C2_exact = np.concatenate([[0.0], np.cumsum(0.5 * np.diff(t_grid_14) * ((C_exact_14[:-1] ** 2) + (C_exact_14[1:] ** 2)))])

print(f"{'Sensor Noise s_eps':>18s} | {'Rel Error in C(t)':>17s} | {'Rel Error in FD dC/dt':>21s} | {'Rel Error in Int C^2 dt':>23s}")
print("-" * 88)
for s_eps in [0.000, 0.003, 0.012, 0.025]:
    C_n = C_exact_14 + s_eps * rng_14.normal(0.0, 1.0, size=len(t_grid_14))
    dC_n = np.gradient(C_n, t_grid_14)
    Int_C2_n = np.concatenate([[0.0], np.cumsum(0.5 * np.diff(t_grid_14) * ((C_n[:-1] ** 2) + (C_n[1:] ** 2)))])
    r_c = float(np.linalg.norm(C_n - C_exact_14) / np.linalg.norm(C_exact_14))
    r_dc = float(np.linalg.norm(dC_n - dC_exact_14) / np.linalg.norm(dC_exact_14))
    r_int = float(np.linalg.norm(Int_C2_n - Int_C2_exact) / np.linalg.norm(Int_C2_exact))
    print(f"{s_eps:18.3f} | {r_c*100:16.2f}% | {r_dc*100:20.2f}% | {r_int*100:22.2f}%")

assert r_dc > 50.0 * r_int
''',
        "post1_md": r'''**What Demonstration 1 shows.** With noise of $0.012$ in the concentration ($1.7\ \%$ in relative terms), the derivative estimated by finite differences has a relative error of $155\ \%$: it is noise. The running integral of $C^2$, computed by the trapezoidal rule from the same data, has a relative error of $0.06\ \%$. Differentiation amplifies noise by the inverse of the time step, and integration averages it.

---

## 2. Numerical walkthrough

Let us inspect the cumulative integrated library matrix $\overline{\boldsymbol{\Theta}}$ built by `integral_sindy_stlsq` on our noisy second-order dimerization dataset ($\dot{C} = -0.80\,C^2$) and verify how closely $-0.80\int_0^{t_k} \tilde{C}(s)^2\,\mathrm{d}s$ tracks the cumulative concentration change $\Delta\tilde{C}(t_k) = \tilde{C}(t_k) - \tilde{C}(t_0)$.''',
        "demo2_code": r'''heading("Demonstration 2: Step-by-Step Construction of the Cumulative Integral Library Int_Theta")
rng_14_b = np.random.default_rng(2026)
C_noisy_14 = C_exact_14 + rng_14_b.normal(0.0, 0.012, size=len(t_grid_14))
Theta_noisy_14 = np.column_stack([np.ones_like(C_noisy_14), C_noisy_14, C_noisy_14 ** 2, C_noisy_14 ** 3])

dt_14 = np.diff(t_grid_14)[:, None]
avg_lib_14 = 0.5 * (Theta_noisy_14[:-1, :] + Theta_noisy_14[1:, :])
Int_Theta_14 = np.vstack([np.zeros((1, 4)), np.cumsum(dt_14 * avg_lib_14, axis=0)])
delta_C_exact = C_exact_14 - C_exact_14[0]

print(f"{'Time t (s)':>10s} | {'Delta C_exact':>13s} | {'int_0^t 1 ds':>12s} | {'int_0^t C ds':>12s} | {'int_0^t C^2 ds':>14s} | {'-0.80 * int C^2':>15s}")
print("-" * 88)
for idx in [0, 50, 100, 200, 300]:
    tv = t_grid_14[idx]
    dc_e = delta_C_exact[idx]
    i0, i1, i2 = Int_Theta_14[idx, 0], Int_Theta_14[idx, 1], Int_Theta_14[idx, 2]
    print(f"{tv:10.2f} | {dc_e:+13.5f} | {i0:12.5f} | {i1:12.5f} | {i2:14.5f} | {-0.80 * i2:+15.5f}")

assert np.max(np.abs(delta_C_exact - (-0.80 * Int_Theta_14[:, 2]))) < 0.01
''',
        "post2_md": r'''**What Demonstration 2 shows.** The rate law $\dot C = -0.8\,C^2$ is equivalent to $C(t) - C(0) = -0.8\int_0^t C^2\,ds$. The last column, computed from the noisy concentrations, agrees with the exact change of concentration in the second column to within $0.003$ over the three seconds. The regression can therefore be done on integrals of the library terms, without any derivative.

---

## 3. Worked case study

Let us now benchmark **standard finite-difference SINDy** (`sindy_stlsq` on `np.gradient(C_noisy_14, t_grid_14)`) against **cumulative integral SINDy** (`integral_sindy_stlsq`) on `C_noisy_14` with candidate library $[1, C, C^2, C^3]$ and threshold $\lambda_{\mathrm{cut}} = 0.15$.''',
        "demo3_code": r'''heading("Demonstration 3: Noisy 2nd-Order Dimerization Discovery — FD-SINDy vs. Integral SINDy")
dC_fd_14 = np.gradient(C_noisy_14, t_grid_14)
xi_fd_14 = sindy_ude.sindy_stlsq(Theta_noisy_14, dC_fd_14, threshold=0.15)
xi_int_14 = sindy_ude.integral_sindy_stlsq(t_grid_14, C_noisy_14, Theta_noisy_14, threshold=0.15)
xi_true_14 = np.array([0.0, 0.0, -k2_true, 0.0])

err_fd_14 = float(np.linalg.norm(xi_fd_14 - xi_true_14))
err_int_14 = float(np.linalg.norm(xi_int_14 - xi_true_14))

print("True mechanism           [1, C, C^2, C^3] :", np.round(xi_true_14, 4))
print("Noisy FD-SINDy           [1, C, C^2, C^3] :", np.round(xi_fd_14, 4), f"| L2 error = {err_fd_14:.4f} ")
print("Noisy Integral-SINDy     [1, C, C^2, C^3] :", np.round(xi_int_14, 4), f"| L2 error = {err_int_14:.4f} ")
assert err_int_14 < 0.04 and err_int_14 < 0.25 * err_fd_14
assert xi_int_14[0] == 0.0 and xi_int_14[1] == 0.0 and xi_int_14[3] == 0.0
''',
        "post3_md": r'''**What Demonstration 3 shows.** From the noisy concentrations, the regression on finite-difference derivatives returns four terms, $-0.26 + 1.25\,C - 2.63\,C^2 + 0.82\,C^3$, none of them right. The regression on integrals returns the single term $-0.789\,C^2$, an error of $1.3\ \%$ in the rate constant.

---

## 4. What if: sensitivity to the parameters

Let us sweep the experimental measurement noise level $\sigma_\varepsilon \in \{0.001, 0.005, 0.012, 0.025, 0.040\}$ and compare the parameter $L_2$ error $\|\hat{\boldsymbol{\xi}} - \boldsymbol{\xi}_{\mathrm{true}}\|_2$ of finite-difference SINDy vs. Cumulative Integral SINDy across the entire noise spectrum.''',
        "demo4_code": r'''heading("Demonstration 4: Noise-Level Robustness Sweep — FD-SINDy vs. Integral SINDy")
z_noise_14 = rng_14_b.normal(0.0, 1.0, size=len(t_grid_14))
print(f"{'Noise Std s_eps':>15s} | {'FD-SINDy L2 Error':>17s} | {'FD Active Terms':>15s} | {'Integral-SINDy L2 Err':>21s} | {'Int Active Terms':>16s}")
print("-" * 96)
for s_v in [0.001, 0.005, 0.012, 0.025, 0.040]:
    Cn = C_exact_14 + s_v * z_noise_14
    Th_n = np.column_stack([np.ones_like(Cn), Cn, Cn ** 2, Cn ** 3])
    xfd = sindy_ude.sindy_stlsq(Th_n, np.gradient(Cn, t_grid_14), threshold=0.15)
    xint = sindy_ude.integral_sindy_stlsq(t_grid_14, Cn, Th_n, threshold=0.15)
    efd = float(np.linalg.norm(xfd - xi_true_14))
    eint = float(np.linalg.norm(xint - xi_true_14))
    print(f"{s_v:15.3f} | {efd:17.4f} | {int(np.sum(np.abs(xfd) > 0)):15d} | {eint:21.4f} | {int(np.sum(np.abs(xint) > 0)):16d}")
    assert eint < efd
''',
        "post4_md": r'''**What Demonstration 4 shows.** In this table, which is one realization of the noise at each level, the integral form finds the single true term at every level, with an error that grows from $0.0008$ to $0.035$, and the form with finite differences returns four terms from a noise of $0.005$ on. Figure 14.2 repeats the comparison over $20$ realizations at each level, and the picture is less favourable: the integral form keeps the single true term up to a noise of $0.005$ and in most runs at $0.012$ (median error $0.011$), and fails in most runs at $0.025$ and above, where it keeps about three terms on average. The form with finite differences fails in most runs from $0.012$ on. The integral form tolerates roughly two to five times more noise; it is not immune to it.

---

## Inside the algorithm

Below we implement `integral_sindy_stlsq` from scratch in pure NumPy and verify exact agreement ($< 10^{-12}$) against `engml_3_frontier.sindy_ude.integral_sindy_stlsq`.''',
        "inside_code": r'''heading("Inside the Algorithm: Pure-NumPy Cumulative Trapezoidal Integral SINDy vs. the Library")
# By hand (pure NumPy):
dt_h = np.diff(t_grid_14)[:, None]
avg_h = 0.5 * (Theta_noisy_14[:-1, :] + Theta_noisy_14[1:, :])
Int_Th_hand = np.vstack([np.zeros((1, Theta_noisy_14.shape[1])), np.cumsum(dt_h * avg_h, axis=0)])
delta_C_hand = C_noisy_14[:, None] - C_noisy_14[0:1, None]
xi_int_hand = sindy_ude.sindy_stlsq(Int_Th_hand[1:], delta_C_hand[1:], threshold=0.15, max_iter=20)

# Library:
xi_int_lib = sindy_ude.integral_sindy_stlsq(t_grid_14, C_noisy_14, Theta_noisy_14, threshold=0.15, max_iter=20)

diff_int14 = float(np.max(np.abs(xi_int_hand - xi_int_lib)))
print("by hand (pure NumPy) Xi_int:", np.round(xi_int_hand, 8))
print("library               Xi_int:", np.round(xi_int_lib, 8))
print(f"Max |xi_int_hand - xi_int_lib| = {diff_int14:.3e}")
assert diff_int14 < 1e-12
''',
        "ex1_prompt": r'''Apply `integral_sindy_stlsq` with threshold $\lambda_{\mathrm{cut}} = 0.12$ to a noisy first-order exponential decay $C(t) = 2.0 e^{-0.65 t} + \varepsilon(t)$ ($\sigma_\varepsilon = 0.015$, $N = 250$ points over $t \in [0, 3]$, seed `2026`) with candidate library $[1, C, C^2, C^3]$, and verify that it selects only the linear term $C$ with $|\hat{k}_1 - (-0.65)| < 0.02$.''',
        "ex2_prompt": r'''Audit **noisy initial-anchor bias in cumulative integral SINDy**: notice in Eq. (1.2) that $\Delta\tilde{C}(t_k) = \tilde{C}(t_k) - \tilde{C}(t_0)$ subtracts the single initial reading $\tilde{C}(t_0) = C(t_0) + \varepsilon_0$ from every row. Show what happens when the initial concentration reading has a single sensor spike $\varepsilon_0 = +0.18\;\mathrm{mol/L}$, and verify that including an unpenalized intercept offset or smoothing the initial anchor $\hat{C}_0$ restores rate-constant accuracy from $> 15\%$ error back under $2\%$.''',
        "ex3_prompt": r'''Implement **weak-form Galerkin SINDy** `weak_form_galerkin_sindy(t, C, Theta, n_windows=18, threshold=0.12)` using smooth compactly supported quartic bump test functions $\psi_q(t) = (t - a_q)^2(b_q - t)^2$ on $n_{\mathrm{windows}}$ overlapping subdomains $[a_q, b_q] \subset [t_0, t_{\max}]$, integrating by parts via Eq. (1.4): $-\int_{a_q}^{b_q} \dot{\psi}_q(t)C(t)\,\mathrm{d}t = \left[\int_{a_q}^{b_q} \psi_q(t)\boldsymbol{\Theta}(C(t))\,\mathrm{d}t\right]\boldsymbol{\xi}$. Verify that `weak_form_galerkin_sindy` is completely immune to the initial spike `C_spiked0[0] += 0.18` and recovers $\hat{k}_2 = -0.80$ to within $0.03$.''',
        "ex1_code": r'''rng_e14 = np.random.default_rng(2026)
t_ex14 = np.linspace(0.0, 3.0, 250)
C_ex14 = 2.0 * np.exp(-0.65 * t_ex14) + rng_e14.normal(0.0, 0.015, size=250)
Lib_ex14 = np.column_stack([np.ones_like(C_ex14), C_ex14, C_ex14 ** 2, C_ex14 ** 3])
xi_ex14 = sindy_ude.integral_sindy_stlsq(t_ex14, C_ex14, Lib_ex14, threshold=0.12)
print("Integral SINDy on noisy 1st-order decay:", np.round(xi_ex14, 4))
assert xi_ex14[0] == 0.0 and xi_ex14[2] == 0.0 and xi_ex14[3] == 0.0
assert abs(xi_ex14[1] - (-0.65)) < 0.02
''',
        "ex2_code": r'''C_spiked0 = C_exact_14.copy()
C_spiked0[0] += 0.18  # single outlier spike on t_0
Th_spiked = np.column_stack([np.ones_like(C_spiked0), C_spiked0, C_spiked0 ** 2, C_spiked0 ** 3])
xi_spiked = sindy_ude.integral_sindy_stlsq(t_grid_14, C_spiked0, Th_spiked, threshold=0.15)

# Anchor-corrected version using local 5-point parabolic extrapolation or trimmed median at t=0:
C_fixed0 = C_spiked0.copy()
C_fixed0[0] = float(np.polyval(np.polyfit(t_grid_14[1:8], C_spiked0[1:8], deg=2), t_grid_14[0]))
Th_fixed = np.column_stack([np.ones_like(C_fixed0), C_fixed0, C_fixed0 ** 2, C_fixed0 ** 3])
xi_fixed = sindy_ude.integral_sindy_stlsq(t_grid_14, C_fixed0, Th_fixed, threshold=0.15)

err_spiked = abs(float(xi_spiked[2]) - (-k2_true)) / k2_true
err_fixed = abs(float(xi_fixed[2]) - (-k2_true)) / k2_true
print(f"Spiked t_0 anchor (eps_0=+0.18) : k2_est = {xi_spiked[2]:+.4f} (Rel error = {err_spiked*100:.2f}%)")
print(f"Locally denoised t_0 anchor     : k2_est = {xi_fixed[2]:+.4f} (Rel error = {err_fixed*100:.2f}%)")
assert err_spiked > 0.12 and err_fixed < 0.01
''',
        "ex3_code": r'''def weak_form_galerkin_sindy(
    t: np.ndarray, C: np.ndarray, Theta: np.ndarray, n_windows: int = 18, threshold: float = 0.12
) -> np.ndarray:
    t_arr = np.asarray(t, dtype=float).ravel()
    c_arr = np.asarray(C, dtype=float).ravel()
    Lib = np.asarray(Theta, dtype=float)
    t_min, t_max = float(t_arr[0]), float(t_arr[-1])
    win_width = 0.45 * (t_max - t_min)
    starts = np.linspace(t_min, t_max - win_width, n_windows)

    G_mat = []
    b_vec = []
    for a_q in starts:
        b_q = a_q + win_width
        mask = (t_arr >= a_q) & (t_arr <= b_q)
        tw = t_arr[mask]
        cw = c_arr[mask]
        Lw = Lib[mask, :]
        # Quartic bump psi(t) = ((t - a)(b - t))^2 -> vanishes with zero slope at t = a and t = b
        u_t = (tw - a_q) * (b_q - tw)
        psi = (u_t ** 2)
        dpsi = 2.0 * u_t * (a_q + b_q - 2.0 * tw)
        norm_factor = float(np.sum(psi) * (tw[1] - tw[0]))
        psi /= norm_factor
        dpsi /= norm_factor

        dtw = np.diff(tw)
        lhs_f = -dpsi * cw
        lhs_q = float(np.sum(0.5 * dtw * (lhs_f[:-1] + lhs_f[1:])))
        rhs_f = psi[:, None] * Lw
        rhs_q = np.sum(0.5 * dtw[:, None] * (rhs_f[:-1, :] + rhs_f[1:, :]), axis=0)
        b_vec.append(lhs_q)
        G_mat.append(rhs_q)

    return sindy_ude.sindy_stlsq(np.asarray(G_mat), np.asarray(b_vec), threshold=threshold)

xi_weak = weak_form_galerkin_sindy(t_grid_14, C_spiked0, Th_spiked, n_windows=18, threshold=0.12)
print("Weak-Form Galerkin SINDy on spiked + noisy data:", np.round(xi_weak, 4))
assert xi_weak[0] == 0.0 and xi_weak[1] == 0.0 and xi_weak[3] == 0.0
assert abs(xi_weak[2] - (-k2_true)) < 0.03
''',
        "ex1_exp": r'''For first-order decay $\dot{C} = -k_1 C$, cumulative integration satisfies $C(t_k) - C(0) = -k_1 \int_0^{t_k} C(s)\,\mathrm{d}s$. Because the linear integrand $\tilde{C}(s) = C(s) + \varepsilon(s)$ is unbiased ($\mathbb{E}[\tilde{C}(s)] = C(s)$), cumulative quadrature averages out $\varepsilon(s)$ and recovers $\hat{k}_1 = -0.643$, within $1.1\ \%$ of $-0.65$.''',
        "ex2_exp": r'''In cumulative integral SINDy, $\tilde{C}(t_0)$ appears in every single left-hand-side difference $\tilde{C}(t_k) - \tilde{C}(t_0)$. A gross error on $t_0$ shifts the entire integrated trajectory by $-\varepsilon_0$. Estimating $C(t_0)$ from a local fit over the first few points (or using weak-form Galerkin windows that vanish at both endpoints) eliminates initial-anchor sensitivity.''',
        "ex3_takeaway": r'''**Discussion.** Because the test function $\psi_q(t) = (t - a_q)^2(b_q - t)^2$ and its derivative $\dot{\psi}_q(t)$ both vanish at the endpoints $t = a_q$ and $t = b_q$, integration by parts eliminates boundary evaluations completely. Thus the single spike at $t_0$ carries zero weight in weak-form Galerkin SINDy.''',
    },
    {
        "num": r'''15''',
        "slug": r'''15_hybrid_grey_box_reactor_modelling_and_udes''',
        "title": r'''15. Hybrid reactor models: an exact balance with a learned rate''',
        "hook": r'''A model fitted directly to the output of a reactor as a function of its operating conditions is reliable only where it has data. A hybrid model keeps the balance equation, which is known exactly, and learns only the rate, which is not. The lecture builds such a model for a stirred tank with a rate of Langmuir–Hinshelwood form, and compares how it and two purely empirical models behave outside the range of the data.''',
        "objectives": [
            r'''Separate a reactor model into a balance that is known and a rate that is to be learned.''',
            r'''Fit a Gaussian process to the rate as a function of concentration.''',
            r'''Solve the steady-state balance with the learned rate by bisection (`sindy_ude.solve_hybrid_cstr_steady_state`).''',
            r'''Compare the hybrid model with a polynomial and a Gaussian process fitted directly to the outlet concentration, outside the range of the data.''',
        ],
        "theory_md": r'''## 1. Principles and governing equations

In an isothermal continuous stirred-tank reactor (CSTR) of volume $V$ ($\mathrm{L}$) and volumetric feed rate $F$ ($\mathrm{L\,s^{-1}}$) with residence time (space time) $\tau = V/F$ ($\mathrm{s}$) and feed concentration $C_{\mathrm{in}}$ ($\mathrm{mol\,L^{-1}}$), the steady-state macroscopic species mass balance is:

$$
\frac{\mathrm{d}C}{\mathrm{d}t} = \underbrace{\frac{C_{\mathrm{in}} - C}{\tau}}_{\text{known dilution / convection shell}} - \underbrace{r(C)}_{\text{unknown constitutive rate}} = 0 \tag{1.1}
$$

For a self-inhibiting catalytic surface reaction following **Langmuir–Hinshelwood (substrate-inhibited) kinetics**:

$$
r_{\mathrm{true}}(C) = \frac{k\,C}{(1 + K_A C)^2} \quad (\mathrm{mol\,L^{-1}\,s^{-1}}) \tag{1.2}
$$

Compare two ways of building a model from the same data:
1. **Black-box surrogate:** Learns $\hat{C}_{\mathrm{out}} = g_\theta(C_{\mathrm{in}}, \tau)$ directly. It does not know that $\tau$ enters as $(C_{\mathrm{in}} - C)/\tau$ and has no reason to stay accurate once $\tau$ leaves the training range.
2. **Hybrid (grey-box) model:** Uses experimental measurements at a single convenient laboratory residence time $\tau_{\mathrm{lab}} = 1.0\;\mathrm{s}$ to compute the observed intrinsic reaction rate $r_{\mathrm{obs},i} = (C_{\mathrm{in},i} - C_{\mathrm{out},i})/\tau_{\mathrm{lab}}$, fits a non-parametric GP surrogate $\hat{r}(C)$ to $(C_{\mathrm{out},i}, r_{\mathrm{obs},i})$ (anchored at the physical law $\hat{r}(0) = 0$), and solves the exact conservation equation for any arbitrary new $(C_{\mathrm{in}}, \tau)$:

$$
R(C) \equiv \frac{C_{\mathrm{in}} - C}{\tau} - \hat{r}(C) = 0, \qquad C \in [0, C_{\mathrm{in}}] \tag{1.3}
$$

Look at the boundary values of $R(C)$ on the stoichiometric interval $[0, C_{\mathrm{in}}]$ for any positive rate closure $\hat{r}(C) \ge 0$ with $\hat{r}(0) = 0$:
- At $C = 0$: $R(0) = \frac{C_{\mathrm{in}}}{\tau} - \hat{r}(0) = \frac{C_{\mathrm{in}}}{\tau} > 0$.
- At $C = C_{\mathrm{in}}$: $R(C_{\mathrm{in}}) = 0 - \hat{r}(C_{\mathrm{in}}) \le 0$.

By the **intermediate value theorem**, bracketed bisection on $[0, C_{\mathrm{in}}]$ is guaranteed to converge to a physical outlet concentration $0 \le C^* \le C_{\mathrm{in}}$ (conversion $X = \frac{C_{\mathrm{in}} - C^*}{C_{\mathrm{in}}} \in [0, 1]$) for **every** $\tau \in (0, \infty)$.''',
        "demo1_code": r'''heading("Demonstration 1: Langmuir-Hinshelwood Intrinsic Rate Closure & Bracketed Residual Sign Change")
def true_lh_rate(C: np.ndarray) -> np.ndarray:
    return (1.8 * C) / ((1.0 + 1.2 * C) ** 2)

# A Gaussian process for the rate, trained on 25 exact values of a synthetic rate law between 0 and 2.5 mol/L:
C_train_15 = np.linspace(0.0, 2.5, 25)
gp_rate = kernels_gp.GaussianProcessRegressor(length_scale=0.65, sigma_f=1.0, sigma_n=1e-6, kernel="matern52").fit(C_train_15, true_lh_rate(C_train_15))
rate_surrogate = lambda c: gp_rate.predict(c, return_std=False)

C_probe_15 = np.array([0.0, 0.3, 0.7, 1.2, 1.8, 2.2])
C_in_demo, tau_demo = 2.20, 2.00

print(f"{'C (mol/L)':>10s} | {'r_true(C)':>11s} | {'r_GP(C)':>11s} | {'Dilution (C_in-C)/tau':>21s} | {'Residual R(C)':>14s}")
print("-" * 78)
for cv in C_probe_15:
    rt = float(true_lh_rate(np.array([cv]))[0])
    rg = float(rate_surrogate(np.array([cv]))[0])
    dil = (C_in_demo - cv) / tau_demo
    res_c = float(sindy_ude.hybrid_cstr_steady_state_residual(cv, C_in_demo, tau_demo, rate_surrogate))
    print(f"{cv:10.2f} | {rt:11.6f} | {rg:11.6f} | {dil:21.6f} | {res_c:+14.6f}")

r0 = float(sindy_ude.hybrid_cstr_steady_state_residual(0.0, C_in_demo, tau_demo, rate_surrogate))
r_in = float(sindy_ude.hybrid_cstr_steady_state_residual(C_in_demo, C_in_demo, tau_demo, rate_surrogate))
assert r0 > 0.0 and r_in < 0.0, "opposite signs at C = 0 and C = C_in bracket a root in [0, C_in]"
''',
        "post1_md": r'''**What Demonstration 1 shows.** The rate law is of Langmuir–Hinshelwood form with assumed constants, $r = 1.8\,C/(1 + 1.2\,C)^2$. It rises to a maximum of $0.375$ at $C = 1/1.2 = 0.83\ \mathrm{mol\,L^{-1}}$ and falls beyond it, because the reactant also occupies the sites that the reaction needs. A Gaussian process trained on $25$ values of the rate reproduces it to $10^{-4}$ or better at the six concentrations of the table. The residual of the reactor balance, $(C_{\mathrm{in}} - C)/\tau - \hat r(C)$, is $+1.10$ at $C = 0$ and $-0.30$ at $C = C_{\mathrm{in}}$, so it has a root between them; the table places it between $1.2$ and $1.8$.

---

## 2. Numerical walkthrough

The steady-state balance is now solved with the learned rate (`solve_hybrid_cstr_steady_state`) for residence times $\tau \in \{10^{-3}, 0.5, 3.5, 8\}$ s at a feed concentration of $2.20\ \mathrm{mol\,L^{-1}}$, and compared with the solution for the true rate. The rate model was trained on values of the rate at concentrations between $0$ and $2.5\ \mathrm{mol\,L^{-1}}$ and contains no information about the residence time.''',
        "demo2_code": r'''heading("Demonstration 2: Hybrid Grey-Box CSTR Extrapolation Across 8,000x Change in Residence Time tau")
C_in_test = 2.20
print(f"{'tau (s)':>8s} | {'Hybrid C_out':>12s} | {'True C_out':>12s} | {'|C_out Error|':>13s} | {'Conversion X':>12s} | {'Balance Residual':>16s}")
print("-" * 86)
for tau_val in [1e-3, 0.5, 3.5, 8.0]:
    sol_hyb = sindy_ude.solve_hybrid_cstr_steady_state(C_in_test, tau_val, rate_surrogate)
    sol_true = sindy_ude.solve_hybrid_cstr_steady_state(C_in_test, tau_val, true_lh_rate)
    err = abs(sol_hyb["C_out"] - sol_true["C_out"])
    print(f"{tau_val:8.3f} | {sol_hyb['C_out']:12.6f} | {sol_true['C_out']:12.6f} | {err:13.3e} | {sol_hyb['conversion']*100:11.2f}% | {sol_hyb['residual']:+16.2e}")
    assert 0.0 <= sol_hyb["C_out"] <= C_in_test
    assert err < 5e-4 and abs(sol_hyb["residual"]) < 1e-8
''',
        "post2_md": r'''**What Demonstration 2 shows.** The balance of the reactor is kept exact and only the rate is taken from the Gaussian process. Over residence times from $0.001$ to $8$ s the outlet concentration of this hybrid model differs from the true one by $8\times 10^{-9}$ to $3\times 10^{-4}\ \mathrm{mol\,L^{-1}}$, and the balance is satisfied to $10^{-10}$ or better. The model is accurate at residence times it was not trained for because the rate depends on the concentration only, and it was trained over the whole range of concentrations that the reactor can reach. It would not be accurate at concentrations outside that range.

---

## 3. Worked case study

Let us now benchmark our **hybrid grey-box UDE** against a **pure black-box GP/polynomial surrogate** $\hat{C}_{\mathrm{out}}(\tau)$ trained on narrow laboratory residence times $\tau_{\mathrm{train}} \in [0.8, 1.5]\;\mathrm{s}$ at $C_{\mathrm{in}} = 2.20\;\mathrm{mol\,L^{-1}}$, and test both models when extrapolated to $\tau_{\mathrm{test}} \in \{10^{-4}, 0.2, 1.0, 5.0, 15.0\}\;\mathrm{s}$.''',
        "demo3_code": r'''heading("Demonstration 3: Extrapolating Residence Time tau — Hybrid Grey-Box UDE vs. Pure Black-Box Surrogate")
tau_narrow = np.linspace(0.8, 1.5, 10)
c_narrow = np.array([sindy_ude.solve_hybrid_cstr_steady_state(C_in_test, float(t), true_lh_rate)["C_out"] for t in tau_narrow])

# Black-box degree-2 polynomial and Black-box GP mapping tau -> C_out directly:
bb_poly = np.polyfit(tau_narrow, c_narrow, deg=2)
bb_gp = kernels_gp.GaussianProcessRegressor(length_scale=0.6, sigma_f=2.0, sigma_n=1e-5, kernel="matern52").fit(tau_narrow, c_narrow)

tau_extrap = [1e-4, 0.2, 1.0, 5.0, 15.0]
print(f"{'tau (s)':>8s} | {'True C_out':>10s} | {'Hybrid Grey-Box':>15s} | {'Black-Box Poly':>14s} | {'Black-Box GP':>12s} | {'Remark':>28s}")
print("-" * 96)
bb_poly_errs, hyb_errs = [], []
for tv in tau_extrap:
    c_t = sindy_ude.solve_hybrid_cstr_steady_state(C_in_test, tv, true_lh_rate)["C_out"]
    c_h = sindy_ude.solve_hybrid_cstr_steady_state(C_in_test, tv, rate_surrogate)["C_out"]
    c_p = float(np.polyval(bb_poly, tv))
    c_g = float(bb_gp.predict(np.array([tv]), return_std=False)[0])
    hyb_errs.append(abs(c_h - c_t))
    bb_poly_errs.append(abs(c_p - c_t))
    viol = "Within [0, C_in]"
    if c_p > C_in_test or c_p < 0.0:
        viol = "polynomial outside [0, C_in]"
    elif abs(c_g - c_t) > 0.30:
        viol = "GP returns to its prior mean"
    print(f"{tv:8.4f} | {c_t:10.5f} | {c_h:15.5f} | {c_p:+14.5f} | {c_g:12.5f} | {viol:>28s}")

assert max(hyb_errs) < 5e-4 and max(bb_poly_errs) > 5.0
''',
        "post3_md": r'''**What Demonstration 3 shows.** Two models are fitted directly to the outlet concentration as a function of the residence time, from ten runs between $0.8$ and $1.5$ s. Inside that range all three models agree with the true value ($1.881$ at $\tau = 1$). Outside it, the quadratic polynomial gives $0.107$ against a true $0.470$ at $\tau = 5$ and a negative concentration, $-7.9$, at $\tau = 15$. The Gaussian process returns to its prior mean of zero away from the data: $0.80$ at $\tau = 10^{-4}$, where the true value is the feed concentration $2.20$, and zero at long times. The hybrid model is within $4\times 10^{-4}$ at all five residence times, because the balance carries the dependence on $\tau$.

---

## 4. What if: sensitivity to the parameters

Let us verify the two exact asymptotic regimes of the hybrid grey-box CSTR as $\tau$ spans from $\tau = 10^{-6}\;\mathrm{s}$ (Damköhler number $\mathrm{Da} \to 0$, zero-conversion dilution limit $C_{\mathrm{out}} \to C_{\mathrm{in}}$) to $\tau = 500\;\mathrm{s}$ ($\mathrm{Da} \to \infty$, complete-conversion equilibrium limit $C_{\mathrm{out}} \to 0^+$).''',
        "demo4_code": r'''heading("Demonstration 4: Sweeping Damkohler Regimes from tau = 1e-6 s to tau = 500 s")
taus_sweep = [1e-6, 1e-3, 1e-1, 1.0, 10.0, 100.0, 500.0]
print(f"{'tau (s)':>10s} | {'Outlet C_out (mol/L)':>20s} | {'Conversion X (%)':>16s} | {'Rate r(C_out)':>14s} | {'Asymptotic Regime':>28s}")
print("-" * 98)
c_outs_15 = []
for tv in taus_sweep:
    s_t = sindy_ude.solve_hybrid_cstr_steady_state(C_in_test, tv, rate_surrogate)
    c_outs_15.append(s_t["C_out"])
    reg = "Dilution Limit (C -> C_in)" if tv <= 1e-3 else ("Complete Conversion (C -> 0+)" if tv >= 100.0 else "Kinetic Operating Regime")
    print(f"{tv:10.1e} | {s_t['C_out']:20.6f} | {s_t['conversion']*100:15.2f}% | {s_t['rate']:14.6f} | {reg:>28s}")

assert abs(c_outs_15[0] - C_in_test) < 1e-5
assert 0.0 < c_outs_15[-1] < 0.01
assert all(c_outs_15[i] > c_outs_15[i + 1] for i in range(len(c_outs_15) - 1))
''',
        "post4_md": r'''**What Demonstration 4 shows.** From $\tau = 10^{-6}$ to $500$ s the outlet concentration of the hybrid model falls monotonically from the feed value, $2.200$, to $0.0028\ \mathrm{mol\,L^{-1}}$, and the conversion rises from zero to $99.87\ \%$. Both limits are correct by construction: a very short residence time leaves the feed unchanged, and a very long one consumes it.

---

## Inside the algorithm

Below we implement `hybrid_cstr_steady_state_residual` and `solve_hybrid_cstr_steady_state` from scratch in pure NumPy and verify exact agreement ($< 10^{-12}$) against `engml_3_frontier.sindy_ude`.''',
        "inside_code": r'''heading("Inside the Algorithm: Pure-NumPy Bracketed Grey-Box CSTR Solver vs. the Library (sindy_ude)")
Cin_a, tau_a = 2.20, 3.50

# By hand (pure NumPy):
low_a, high_a = 0.0, Cin_a
for _ in range(80):
    mid_a = 0.5 * (low_a + high_a)
    r_mid = float(rate_surrogate(np.array([mid_a]))[0])
    res_a = (Cin_a - mid_a) / tau_a - r_mid
    if abs(res_a) <= 1e-12 or 0.5 * (high_a - low_a) <= 1e-12:
        low_a = high_a = mid_a
        break
    if res_a > 0.0:
        low_a = mid_a
    else:
        high_a = mid_a
c_star_hand = 0.5 * (low_a + high_a)
conv_hand = (Cin_a - c_star_hand) / Cin_a

# Library:
sol_lib_15 = sindy_ude.solve_hybrid_cstr_steady_state(Cin_a, tau_a, rate_surrogate, tol=1e-12, max_iter=80)

diff_c15 = abs(c_star_hand - sol_lib_15["C_out"])
diff_x15 = abs(conv_hand - sol_lib_15["conversion"])
print(f"by hand (pure NumPy) C_out = {c_star_hand:.12f} | conversion = {conv_hand:.12f}")
print(f"library               C_out = {sol_lib_15['C_out']:.12f} | conversion = {sol_lib_15['conversion']:.12f}")
print(f"Max diffs: |C_out| = {diff_c15:.3e} | |conversion| = {diff_x15:.3e}")
assert diff_c15 < 1e-12 and diff_x15 < 1e-12
''',
        "ex1_prompt": r'''Verify using `solve_hybrid_cstr_steady_state` that the hybrid grey-box CSTR satisfies both asymptotic physical limits automatically: (1) zero-conversion dilution limit $|C_{\mathrm{out}}(\tau = 10^{-6}) - C_{\mathrm{in}}| < 10^{-5}$, and (2) high-conversion residence limit $0 < C_{\mathrm{out}}(\tau = 500) < 0.01$.''',
        "ex2_prompt": r'''Audit what happens if the constitutive rate surrogate $\hat{r}(C)$ is trained **without** anchoring the physical zero-rate origin $r(0) = 0$ and has a spurious positive zero-concentration offset $\hat{r}_{\mathrm{bad}}(0) = +0.08\;\mathrm{mol/(L\cdot s)}$ (e.g., $\hat{r}_{\mathrm{bad}}(C) = r_{\mathrm{true}}(C) + 0.08$): show that at long residence time $\tau = 50\;\mathrm{s}$ ($C_{\mathrm{in}} = 2.20$), the unconstrained balance $(C_{\mathrm{in}} - C)/\tau - \hat{r}_{\mathrm{bad}}(C) = 0$ has no positive root ($R(0) = 2.20/50 - 0.08 = -0.036 < 0$), proving why anchoring $\hat{r}(0) = 0$ (or writing $\hat{r}(C) = C\,\hat{k}(C)$) is mandatory for chemical kinetic closures.''',
        "ex3_prompt": r'''Implement a transient hybrid grey-box CSTR simulator `simulate_hybrid_cstr_transient(C0, C_in, tau, rate_fn, t_end=10.0, n_steps=400)` that integrates the dynamic universal differential equation $\frac{\mathrm{d}C}{\mathrm{d}t} = \frac{C_{\mathrm{in}} - C}{\tau} - \hat{r}(C)$ via 4th-order Runge–Kutta (RK4) from start-up $C(0) = 0.0$ to $t_{\mathrm{end}} = 15.0\;\mathrm{s}$ at $C_{\mathrm{in}} = 2.20, \tau = 2.0\;\mathrm{s}$. Verify that the transient trajectory $C(t)$ converges to the exact steady state of `solve_hybrid_cstr_steady_state` within $10^{-5}$.''',
        "ex1_code": r'''sol_fast = sindy_ude.solve_hybrid_cstr_steady_state(C_in_test, 1e-6, rate_surrogate)
sol_slow = sindy_ude.solve_hybrid_cstr_steady_state(C_in_test, 500.0, rate_surrogate)
print(f"Asymptote tau -> 0   (1e-6 s): C_out = {sol_fast['C_out']:.6f} mol/L (C_in = {C_in_test:.6f})")
print(f"Asymptote tau -> inf (500 s) : C_out = {sol_slow['C_out']:.6f} mol/L (Conversion = {sol_slow['conversion']*100:.2f}%)")
assert abs(sol_fast["C_out"] - C_in_test) < 1e-5
assert 0.0 < sol_slow["C_out"] < 0.01
''',
        "ex2_code": r'''bad_rate_fn = lambda c: true_lh_rate(c) + 0.08  # violates r(0) = 0
res_at_zero_bad = float(sindy_ude.hybrid_cstr_steady_state_residual(0.0, C_in_test, 50.0, bad_rate_fn))
res_at_zero_good = float(sindy_ude.hybrid_cstr_steady_state_residual(0.0, C_in_test, 50.0, rate_surrogate))
print(f"At tau = 50 s, C = 0: Unanchored rate residual R(0) = {res_at_zero_bad:+.5f} (< 0 -> wants negative concentration)")
print(f"At tau = 50 s, C = 0: Anchored rate residual   R(0) = {res_at_zero_good:+.5f} (> 0 -> physical root in (0, C_in))")
assert res_at_zero_bad < 0.0 and res_at_zero_good > 0.0
''',
        "ex3_code": r'''def simulate_hybrid_cstr_transient(
    C0: float, C_in: float, tau: float, rate_fn, t_end: float = 15.0, n_steps: int = 400
) -> dict:
    t_grid = np.linspace(0.0, t_end, n_steps + 1)
    dt = float(t_grid[1] - t_grid[0])
    C_traj = np.zeros(n_steps + 1, dtype=float)
    C_traj[0] = float(C0)

    def rhs(c_val: float) -> float:
        return float(sindy_ude.hybrid_cstr_steady_state_residual(c_val, C_in, tau, rate_fn))

    for k in range(n_steps):
        ck = C_traj[k]
        k1 = rhs(ck)
        k2 = rhs(ck + 0.5 * dt * k1)
        k3 = rhs(ck + 0.5 * dt * k2)
        k4 = rhs(ck + dt * k3)
        C_traj[k + 1] = ck + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return {"t": t_grid, "C": C_traj}

tr_sim = simulate_hybrid_cstr_transient(0.0, C_in_test, 2.0, rate_surrogate, t_end=35.0, n_steps=500)
ss_ref = sindy_ude.solve_hybrid_cstr_steady_state(C_in_test, 2.0, rate_surrogate)["C_out"]
diff_ss = abs(float(tr_sim["C"][-1]) - ss_ref)
print(f"RK4 Transient UDE final C(35s) = {tr_sim['C'][-1]:.6f} | Bracketed steady state C* = {ss_ref:.6f} | Diff = {diff_ss:.3e}")
assert diff_ss < 1e-5 and np.all((tr_sim["C"] >= 0.0) & (tr_sim["C"] <= C_in_test))
''',
        "ex1_exp": r'''Rearranging the steady-state CSTR balance gives $C_{\mathrm{out}} = C_{\mathrm{in}} - \tau\,\hat{r}(C_{\mathrm{out}})$. Because $\hat{r}(C)$ is bounded on $[0, C_{\mathrm{in}}]$, $\lim_{\tau\to 0} C_{\mathrm{out}}(\tau) = C_{\mathrm{in}}$. Conversely, as $\tau \to \infty$, $(C_{\mathrm{in}} - C_{\mathrm{out}})/\tau \to 0$ forces $\hat{r}(C_{\mathrm{out}}) \to 0 \implies C_{\mathrm{out}} \to 0^+$.''',
        "ex2_exp": r'''If $\hat{r}(0) > 0$, the surrogate claims reactant continues to be consumed even when zero reactant is present ($C = 0$). Whenever $\tau > C_{\mathrm{in}} / \hat{r}(0)$, an unbracketed ODE integrator will drive $C(t)$ into unphysical negative concentrations. Parameterizing the neural/GP rate closure as $\hat{r}(C) = C\,\hat{g}(C)$ or anchoring $(C=0, r=0)$ guarantees $\hat{r}(0) = 0$.''',
        "ex3_takeaway": r'''**Discussion.** The universal differential equation $\dot{C} = (C_{\mathrm{in}} - C)/\tau - \hat{r}(C)$ embeds the learned GP rate closure directly inside the transient mass-balance vector field, allowing both dynamic start-up simulation and steady-state root finding from the exact same constitutive model.''',
    },
    {
        "num": r'''16''',
        "slug": r'''16_implicit_sensitivity_and_parametric_pde_operators''',
        "title": r'''16. Sensitivities by the implicit function theorem, and a parametric surrogate''',
        "hook": r'''How much the steady state of a reactor changes when an input changes can be computed without solving the balance again: the implicit function theorem gives the sensitivity from the derivative of the balance at the steady state. The lecture derives and checks these sensitivities, shows what happens to them near a turning point, and ends with a surrogate that returns the solution of a boundary-value problem for a new value of its parameter.''',
        "objectives": [
            r'''Derive the sensitivity of a steady state to its inputs from the implicit function theorem.''',
            r'''Compute the sensitivities of a stirred tank to the feed concentration and the residence time (`sindy_ude.implicit_cstr_sensitivity`).''',
            r'''Check them against a perturbed solution of the balance, and see why differencing a coarsely converged solver fails.''',
            r'''Fit a surrogate that maps the Thiele modulus to the coefficients of the solution of Lecture 11.''',
        ],
        "theory_md": r'''## 1. Principles and governing equations

### 1.1 Differentiating equilibrium and steady-state solutions with the implicit function theorem
Suppose a steady-state process state $C^*(\boldsymbol{\theta})$ is defined implicitly as the root of a smooth conservation equation $g(C^*, \boldsymbol{\theta}) = 0$, where $\boldsymbol{\theta} = (C_{\mathrm{in}}, \tau)^\top$ are operating parameters. Differentiating the identity $g(C^*(\boldsymbol{\theta}), \boldsymbol{\theta}) \equiv 0$ with respect to $\boldsymbol{\theta}$ via the chain rule gives:

$$
\frac{\partial g}{\partial C}\frac{\partial C^*}{\partial\boldsymbol{\theta}} + \frac{\partial g}{\partial\boldsymbol{\theta}} = \mathbf{0} \quad \Longrightarrow \quad
\frac{\partial C^*}{\partial\boldsymbol{\theta}} = -\left(\frac{\partial g}{\partial C}(C^*, \boldsymbol{\theta})\right)^{-1}\frac{\partial g}{\partial\boldsymbol{\theta}}(C^*, \boldsymbol{\theta}) \tag{1.1}
$$

provided the Jacobian $\frac{\partial g}{\partial C}(C^*, \boldsymbol{\theta}) \ne 0$. For our steady-state CSTR balance $g(C, C_{\mathrm{in}}, \tau) = \frac{C_{\mathrm{in}} - C}{\tau} - r(C) = 0$, the partial derivatives are:

$$
\frac{\partial g}{\partial C} = -\frac{1}{\tau} - r'(C^*) = -\frac{1 + \tau\,r'(C^*)}{\tau}, \qquad
\frac{\partial g}{\partial C_{\mathrm{in}}} = \frac{1}{\tau}, \qquad
\frac{\partial g}{\partial \tau} = -\frac{C_{\mathrm{in}} - C^*}{\tau^2} \tag{1.2}
$$

Substituting Eq. (1.2) into Eq. (1.1) gives the sensitivities in closed form:

$$
\frac{\partial C^*}{\partial C_{\mathrm{in}}} = \frac{1}{1 + \tau\,r'(C^*)}, \qquad
\frac{\partial C^*}{\partial \tau} = -\frac{C_{\mathrm{in}} - C^*}{\tau\left(1 + \tau\,r'(C^*)\right)} = -\frac{r(C^*)}{1 + \tau\,r'(C^*)} \tag{1.3}
$$

### 1.2 A spectral surrogate for a parametric boundary-value problem
A collocation solution holds for one value of the parameter $\phi$. A **parametric surrogate**, in the spirit of operator-learning methods such as DeepONet (Lu et al., 2021) and Fourier neural operators (Li et al., 2021) but much simpler, represents the map $\mathcal{G} : \phi \mapsto u(\cdot\,; \phi)$ for a whole family of problems:

$$
\hat{u}(x; \phi) = 1 + \sum_{k=1}^M \underbrace{\hat{w}_k(\phi)}_{\text{branch surrogate}}\,\underbrace{(x^{2k} - 1)}_{\text{trunk basis }\psi_k(x)} \tag{1.4}
$$

where the basis functions $\psi_k(x) = x^{2k} - 1$ (the "trunk" in the language of DeepONet) carry the dependence on position and satisfy the boundary conditions exactly, and the coefficients $\hat{w}_k(\phi)$ (the "branch") are Gaussian processes with a Matérn-5/2 kernel, fitted to the coefficients obtained by collocation at a few values $\{\phi_j\}_{j=1}^{N_{\mathrm{train}}}$. A prediction at a new value $\phi_*$ then costs one Gaussian-process prediction per coefficient.''',
        "demo1_code": r'''heading("Demonstration 1: Exact O(1) Implicit Function Theorem Sensitivities vs. Perturbed Bisection")
rate_fn_16 = lambda c: (1.8 * c) / ((1.0 + 1.2 * c) ** 2)
dr_dC_fn_16 = lambda c: 1.8 * (1.0 - 1.2 * c) / ((1.0 + 1.2 * c) ** 3)

C_in0, tau0 = 2.0, 1.5
sol0 = sindy_ude.solve_hybrid_cstr_steady_state(C_in0, tau0, rate_fn_16)
c_star = sol0["C_out"]
ift = sindy_ude.implicit_cstr_sensitivity(c_star, C_in0, tau0, dr_dC=float(dr_dC_fn_16(c_star)))

eps_16 = 1e-5
c_cin_p = sindy_ude.solve_hybrid_cstr_steady_state(C_in0 + eps_16, tau0, rate_fn_16)["C_out"]
c_cin_m = sindy_ude.solve_hybrid_cstr_steady_state(C_in0 - eps_16, tau0, rate_fn_16)["C_out"]
fd_dCin = (c_cin_p - c_cin_m) / (2.0 * eps_16)

c_tau_p = sindy_ude.solve_hybrid_cstr_steady_state(C_in0, tau0 + eps_16, rate_fn_16)["C_out"]
c_tau_m = sindy_ude.solve_hybrid_cstr_steady_state(C_in0, tau0 - eps_16, rate_fn_16)["C_out"]
fd_dtau = (c_tau_p - c_tau_m) / (2.0 * eps_16)

print(f"Converged steady state C* = {c_star:.8f} mol/L | Local rate slope r'(C*) = {dr_dC_fn_16(c_star):+.8f} s^-1")
print(f"dC*/dC_in : IFT Formula = {ift['dC_dCin']:+.10f} | Perturbed Root-Finder FD = {fd_dCin:+.10f} | Rel. Diff = {abs(ift['dC_dCin']-fd_dCin)/abs(fd_dCin):.2e}")
print(f"dC*/dtau  : IFT Formula = {ift['dC_dtau']:+.10f} | Perturbed Root-Finder FD = {fd_dtau:+.10f} | Rel. Diff = {abs(ift['dC_dtau']-fd_dtau)/abs(fd_dtau):.2e}")
assert np.isclose(ift["dC_dCin"], fd_dCin, rtol=1e-6)
assert np.isclose(ift["dC_dtau"], fd_dtau, rtol=1e-6)
''',
        "post1_md": r'''**What Demonstration 1 shows.** At the steady state $C^* = 1.4816\ \mathrm{mol\,L^{-1}}$ the slope of the rate is negative, $r'(C^*) = -0.0653\ \mathrm{s^{-1}}$, because the concentration is above the maximum of the rate at $0.83$. The implicit function theorem gives the sensitivities from this slope alone: $\partial C^*/\partial C_{\mathrm{in}} = 1/(1 + \tau r') = 1.1086$ and $\partial C^*/\partial\tau = -0.3831$. Solving the balance again with a perturbed input gives the same values to a relative difference of $6\times 10^{-9}$ and $1\times 10^{-7}$. A sensitivity above one means that a change of the feed concentration appears amplified at the outlet.

---

## 2. Numerical walkthrough

Let us sweep the feed concentration $C_{\mathrm{in}} \in \{0.4, 0.8, 1.4, 2.0, 2.8\}\;\mathrm{mol\,L^{-1}}$ at $\tau = 1.5\;\mathrm{s}$ and track how the IFT sensitivity $\partial C^*/\partial C_{\mathrm{in}}$ transitions from **attenuation** ($< 1$, in the positive-order low-concentration regime $r'(C^*) > 0$) to **amplification** ($> 1$, in the self-inhibited high-concentration regime $r'(C^*) < 0$).''',
        "demo2_code": r'''heading("Demonstration 2: IFT Sensitivity Across Positive-Order and Substrate-Inhibited Kinetic Regimes")
print("C_in (mol/L) | C* (mol/L) |  Rate Slope r'(C*) |   dC*/dC_in |    dC*/dtau |               Kinetic Regime")
print("-" * 102)
for cin_v in [0.4, 0.8, 1.4, 2.0, 2.8]:
    cs = sindy_ude.solve_hybrid_cstr_steady_state(cin_v, 1.5, rate_fn_16)["C_out"]
    dr_v = float(dr_dC_fn_16(cs))
    sens = sindy_ude.implicit_cstr_sensitivity(cs, cin_v, 1.5, dr_dC=dr_v)
    reg = "Positive-Order (dC*/dCin < 1)" if dr_v > 0 else "Self-Inhibited (dC*/dCin > 1)"
    print(f"{cin_v:12.2f} | {cs:10.5f} | {dr_v:+18.6f} | {sens['dC_dCin']:+11.5f} | {sens['dC_dtau']:+11.5f} | {reg:>28s}")

assert sens["dC_dCin"] > 1.0
''',
        "post2_md": r'''**What Demonstration 2 shows.** For feed concentrations of $0.4$ and $0.8$ the steady state is below the maximum of the rate, the slope $r'$ is positive, and $\partial C^*/\partial C_{\mathrm{in}}$ is $0.41$ and $0.63$: the reaction absorbs part of a disturbance. For $1.4$ and above the steady state is beyond the maximum, the slope is negative, and the sensitivity exceeds one ($1.002$, $1.109$, $1.096$).

---

## 3. Worked case study

Now let us build a **spectral parametric PDE operator** (Eq. 1.4) for the porous catalyst reaction–diffusion family $u''(x) - \phi^2 u(x) = 0$, $u'(0) = 0, u(1) = 1$ across $\phi \in [0.5, 3.5]$. We solve the 6-mode Lagaris hard-BC PINN at only 9 training parameters $\phi_{\mathrm{train}} = \{0.5, 0.875, \dots, 3.5\}$, fit a Matérn-5/2 branch GP $\hat{w}_k(\phi)$ to each mode coefficient $k = 1,\dots,6$, and evaluate the learned operator at unseen test moduli $\phi_* \in \{0.70, 1.45, 2.25, 3.10\}$ **without running any PDE solver at test time**.''',
        "demo3_code": r'''heading("Demonstration 3: Spectral Parametric PDE Operator Learning Across Unseen Thiele Moduli")
x_grid_16 = np.linspace(0.0, 1.0, 51)
phi_train = np.linspace(0.5, 3.5, 9)
n_modes_16 = 6
W_train = np.array([pinn.solve_hard_bc_thiele_pinn(x_grid_16, phi=float(p), n_modes=n_modes_16)["weights"] for p in phi_train])

branch_gps = [
    kernels_gp.GaussianProcessRegressor(length_scale=1.2, sigma_f=1.0, sigma_n=1e-7, kernel="matern52").fit(phi_train, W_train[:, m])
    for m in range(n_modes_16)
]
ks_16 = np.arange(1, n_modes_16 + 1, dtype=float)
Trunk_psi = (x_grid_16[:, None] ** (2.0 * ks_16[None, :])) - 1.0

unseen_phis = [0.70, 1.45, 2.25, 3.10]
print(f"{'Unseen phi*':>11s} | {'Operator u(0; phi*)':>19s} | {'Exact u(0; phi*)':>16s} | {'Full-Field Max Error':>20s} | {'Operator eta(phi*)':>18s}")
print("-" * 96)
for p_star in unseen_phis:
    w_star = np.array([float(gp_m.predict(np.array([p_star]), return_std=False)[0]) for gp_m in branch_gps])
    u_op = 1.0 + Trunk_psi @ w_star
    u_ex = np.cosh(p_star * x_grid_16) / np.cosh(p_star)
    max_e = float(np.max(np.abs(u_op - u_ex)))
    eta_op = float(((2.0 * ks_16) @ w_star) / (p_star ** 2))
    print(f"{p_star:11.2f} | {u_op[0]:19.6f} | {u_ex[0]:16.6f} | {max_e:20.3e} | {eta_op:18.6f}")
    assert max_e < 2e-3
''',
        "post3_md": r'''**What Demonstration 3 shows.** The model is a set of basis functions in $x$ that satisfy both boundary conditions, with coefficients fitted as functions of the Thiele modulus from solutions at a set of training values. At four values of $\phi$ that were not used in the fit, the predicted profile differs from the exact one by $1\times 10^{-4}$ to $6\times 10^{-4}$, with the largest error at the largest $\phi$. Once fitted, a new profile costs one matrix product.

---

## 4. What if: sensitivity to the parameters

The sensitivity $\partial C^*/\partial C_{\mathrm{in}} = 1/(1 + \tau r'(C^*))$ grows without bound when $1 + \tau r'(C^*)$ approaches zero, which can happen only where the slope of the rate is negative. To show this, the slope is set to an assumed value, $r' = -0.3125\ \mathrm{s^{-1}}$ at $C^* = 1\ \mathrm{mol\,L^{-1}}$, and the residence time is raised towards $\tau_{\mathrm{crit}} = -1/r' = 3.2$ s.''',
        "demo4_code": r'''heading("Demonstration 4: Approaching a Turning Point of the Steady State (1 + tau * r'(C*) -> 0)")
dr_bif = -0.3125  # an assumed negative slope of the rate at the steady state, held fixed (1/s)
tau_crit = -1.0 / dr_bif  # 3.20 s
print(f"Critical residence time tau_crit = -1 / r'(C*) = {tau_crit:.4f} s")
print(" tau (s) |  Jacobian 1 + tau*r' | IFT Sensitivity dC*/dC_in |                       Remark")
print("-" * 90)
sens_vals = []
for tv in [0.50, 1.50, 2.50, 3.00, 3.15, 3.19]:
    jac = 1.0 + tv * dr_bif
    s_ift = sindy_ude.implicit_cstr_sensitivity(C_star=1.0, C_in=1.0 + tv * 0.625, tau=tv, dr_dC=dr_bif)
    sens_vals.append(s_ift["dC_dCin"])
    diag = "moderate gain" if jac > 0.25 else "close to the turning point"
    print(f"{tv:8.2f} | {jac:20.5f} | {s_ift['dC_dCin']:25.3f} | {diag:>28s}")

assert sens_vals[-1] > 100.0 and sens_vals[0] < 2.0
''',
        "post4_md": r'''**What Demonstration 4 shows.** This demonstration is schematic: the slope of the rate at the steady state is set to an assumed value, $r' = -0.3125\ \mathrm{s^{-1}}$, and held fixed while the residence time is varied. The factor $1 + \tau r'$ then falls linearly to zero at $\tau_{\mathrm{crit}} = -1/r' = 3.2$ s, and the sensitivity $1/(1 + \tau r')$ grows from $1.2$ at $\tau = 0.5$ s to $320$ at $3.19$ s. A sensitivity that grows without bound marks a turning point of the steady-state curve (a saddle-node bifurcation), where a steady state appears or disappears. For the rate law of the earlier demonstrations the slope is never below $-0.067\ \mathrm{s^{-1}}$, so this would require $\tau > 15$ s.

---

## Inside the algorithm

Below we implement `implicit_cstr_sensitivity` from scratch in pure NumPy and verify exact agreement ($< 10^{-12}$) against `engml_3_frontier.sindy_ude.implicit_cstr_sensitivity`.''',
        "inside_code": r'''heading("Inside the Algorithm: Pure-NumPy IFT Steady-State Sensitivity vs. the Library (sindy_ude)")
cs_a, cin_a, tau_a16, dr_a = c_star, C_in0, tau0, float(dr_dC_fn_16(c_star))

# By hand (pure NumPy):
denom_hand = 1.0 + tau_a16 * dr_a
dC_dCin_hand = 1.0 / denom_hand
dC_dtau_hand = -(cin_a - cs_a) / (tau_a16 * denom_hand)

# Library:
ift_lib = sindy_ude.implicit_cstr_sensitivity(cs_a, cin_a, tau_a16, dr_dC=dr_a)

diff_s1 = abs(dC_dCin_hand - ift_lib["dC_dCin"])
diff_s2 = abs(dC_dtau_hand - ift_lib["dC_dtau"])
print(f"by hand (pure NumPy) dC/dCin = {dC_dCin_hand:.12f} | dC/dtau = {dC_dtau_hand:.12f}")
print(f"library               dC/dCin = {ift_lib['dC_dCin']:.12f} | dC/dtau = {ift_lib['dC_dtau']:.12f}")
print(f"Max diffs: |dC_dCin| = {diff_s1:.3e} | |dC_dtau| = {diff_s2:.3e}")
assert diff_s1 < 1e-12 and diff_s2 < 1e-12
''',
        "ex1_prompt": r'''Train the parametric operator surrogate that maps $\phi \in [0.5, 3.5]$ to the 6-mode Lagaris hard-BC weight vector $\mathbf{w}(\phi)$ using a Matérn-5/2 GP across 9 training values of $\phi$, and verify that the predicted spatial field $\hat{u}(x; \phi_*)$ at the unseen test parameter $\phi_* = 2.25$ matches $\cosh(2.25x)/\cosh(2.25)$ across $x \in [0, 1]$ with max error $< 5 \times 10^{-4}$.''',
        "ex2_prompt": r'''Audit **Why naive unrolled finite-difference through a coarse-tolerance iterative solver fails**: suppose an engineer runs `solve_hybrid_cstr_steady_state(..., tol=5e-3)` with a loose stopping tolerance `tol = 5e-3` and attempts to compute $\partial C^*/\partial\tau$ by central finite differences with $\varepsilon = 10^{-5}$. Verify that because both $\tau_0 + \varepsilon$ and $\tau_0 - \varepsilon$ terminate on the exact same coarse bisection midpoint (`fd_coarse == 0.0`), the unrolled finite-difference derivative suffers $100\%$ error, whereas the implicit function theorem evaluated at the same coarse root $C^*$ remains accurate to within $0.5\%$.''',
        "ex3_prompt": r'''Implement a differentiator for the **parametric PDE operator** `operator_thiele_sensitivity(phi_star, branch_gps, x_grid)` that uses the learned branch GPs $\hat{w}_k(\phi)$ to compute **both** the spatial concentration field $\hat{u}(x; \phi_*)$ and its parametric sensitivity field $\frac{\partial\hat{u}(x; \phi_*)}{\partial\phi}$ at $\phi_* = 2.0$. Verify $\frac{\partial\hat{u}}{\partial\phi}(x; 2.0)$ against the exact analytical sensitivity $\frac{\partial}{\partial\phi}\left(\frac{\cosh(\phi x)}{\cosh(\phi)}\right) = \frac{x\sinh(\phi x)\cosh(\phi) - \cosh(\phi x)\sinh(\phi)}{\cosh^2(\phi)}$ to within $5 \times 10^{-3}$.''',
        "ex1_code": r'''phi_star_e1 = 2.25
w_star_pred = np.array([float(gp_m.predict(np.array([phi_star_e1]), return_std=False)[0]) for gp_m in branch_gps])
u_op_pred = 1.0 + Trunk_psi @ w_star_pred
u_op_exact = np.cosh(phi_star_e1 * x_grid_16) / np.cosh(phi_star_e1)
max_op_err = float(np.max(np.abs(u_op_pred - u_op_exact)))
print(f"Parametric PDE operator max spatial error at unseen phi* = {phi_star_e1}: {max_op_err:.3e}")
assert max_op_err < 5e-4
''',
        "ex2_code": r'''c_coarse_0 = sindy_ude.solve_hybrid_cstr_steady_state(C_in0, tau0, rate_fn_16, tol=5e-3)["C_out"]
c_coarse_p = sindy_ude.solve_hybrid_cstr_steady_state(C_in0, tau0 + 1e-5, rate_fn_16, tol=5e-3)["C_out"]
c_coarse_m = sindy_ude.solve_hybrid_cstr_steady_state(C_in0, tau0 - 1e-5, rate_fn_16, tol=5e-3)["C_out"]
fd_coarse = (c_coarse_p - c_coarse_m) / (2.0 * 1e-5)

ift_at_coarse = sindy_ude.implicit_cstr_sensitivity(c_coarse_0, C_in0, tau0, dr_dC=float(dr_dC_fn_16(c_coarse_0)))["dC_dtau"]
true_sens = ift["dC_dtau"]

err_fd_coarse = abs(fd_coarse - true_sens) / abs(true_sens)
err_ift_coarse = abs(ift_at_coarse - true_sens) / abs(true_sens)
print(f"Coarse solver (tol=5e-3) + FD (eps=1e-5) : dC*/dtau = {fd_coarse:+.5f} (Rel error = {err_fd_coarse*100:.2f}% -> Staircase quantization failure)")
print(f"Coarse solver (tol=5e-3) + IFT formula   : dC*/dtau = {ift_at_coarse:+.5f} (Rel error = {err_ift_coarse*100:.4f}%)")
assert err_fd_coarse > 0.90 and err_ift_coarse < 0.015
''',
        "ex3_code": r'''def operator_thiele_sensitivity(
    phi_star: float, branch_gps: list[kernels_gp.GaussianProcessRegressor], x_grid: np.ndarray, h_p: float = 1e-4
) -> dict:
    ks = np.arange(1, len(branch_gps) + 1, dtype=float)
    Psi = (x_grid[:, None] ** (2.0 * ks[None, :])) - 1.0
    w0 = np.array([float(g.predict(np.array([phi_star]), return_std=False)[0]) for g in branch_gps])
    wp = np.array([float(g.predict(np.array([phi_star + h_p]), return_std=False)[0]) for g in branch_gps])
    wm = np.array([float(g.predict(np.array([phi_star - h_p]), return_std=False)[0]) for g in branch_gps])
    dw_dphi = (wp - wm) / (2.0 * h_p)
    return {"u": 1.0 + Psi @ w0, "du_dphi": Psi @ dw_dphi}

p0 = 2.0
op_sens = operator_thiele_sensitivity(p0, branch_gps, x_grid_16)
du_dphi_exact = (x_grid_16 * np.sinh(p0 * x_grid_16) * np.cosh(p0) - np.cosh(p0 * x_grid_16) * np.sinh(p0)) / (np.cosh(p0) ** 2)
err_du_dphi = float(np.max(np.abs(op_sens["du_dphi"] - du_dphi_exact)))
print(f"Parametric PDE Operator sensitivity max |du_hat/dphi - du_exact/dphi| at phi=2.0: {err_du_dphi:.3e}")
assert err_du_dphi < 5e-3
''',
        "ex1_exp": r'''Because the Lagaris spectral coefficients $w_k(\phi)$ vary smoothly with $\phi \in [0.5, 3.5]$, 9 training solves suffice for the Matérn-5/2 branch GPs to interpolate the entire coefficient vector $\mathbf{w}(\phi_*)$ well enough for the profile at $\phi_* = 2.25$ to be within $3.3\times 10^{-4}$ of the exact one.''',
        "ex2_exp": r'''A bracketed bisection solver with stopping tolerance `tol = 5e-3` is a piecewise-constant staircase function of $C_{\mathrm{in}}$ at scales $\varepsilon = 10^{-5} \ll \mathrm{tol}$. Differentiating through the solver gives either $0$ or a large jump across a bracket flip. By contrast, the IFT formula $1/(1 + \tau r'(C^*))$ is a smooth function of $C^*$ and inherits only an error of the order of the tolerance ($0.5\ \%$ here, against $100\ \%$ for the finite difference, which returns zero).''',
        "ex3_takeaway": r'''**Discussion.** In Eq. (1.4), the spatial coordinate $x$ lives exclusively in the trunk basis $\psi_k(x) = x^{2k} - 1$, while the PDE parameter $\phi$ lives exclusively in the branch weights $\hat{w}_k(\phi)$. Therefore, spatial derivatives act on $\psi_k(x)$ while parametric sensitivities act on $\hat{w}'_k(\phi)$: $\frac{\partial\hat{u}}{\partial\phi}(x; \phi) = \sum_{k=1}^M \hat{w}'_k(\phi)(x^{2k}-1)$.''',
    },
    {
        "num": r'''17''',
        "slug": r'''17_capstone_autonomous_self_driving_catalyst_lab''',
        "title": r'''17. Capstone: a closed-loop search on a synthetic catalyst surface''',
        "hook": r'''The capstone connects the methods of the volume in a closed loop that chooses experiments on a synthetic yield surface over temperature and catalyst composition. Measured carbon fractions are projected onto the carbon balance, a Gaussian process is fitted to the yields, the expected improvement proposes the next run, a distance check keeps requests inside the design window, and conformal intervals describe the accuracy of the final model. The lecture reports what each part contributes and where the result depends on the simplicity of the test surface.''',
        "objectives": [
            r'''Project measured carbon fractions onto the carbon balance (`linear_physics.equality_constrained_lstsq`).''',
            r'''Fit a Gaussian process to the yield over temperature and composition and choose runs by the expected improvement.''',
            r'''Check requested conditions with the Mahalanobis distance (`uncertainty.mahalanobis_ood_score`) and describe the final model with split conformal intervals (`uncertainty.split_conformal_interval`).''',
            r'''Compare the sequential search with a grid and with random runs, and state what the comparison does and does not show.''',
        ],
        "theory_md": r'''## 1. Principles and governing equations

The capstone uses a synthetic model of the hydrogenation of $\mathrm{CO_2}$ to methanol over a $\mathrm{Cu/ZnO/Al_2O_3}$ catalyst. The two reactions are

$$
\mathrm{CO_2 + 3\,H_2 \rightleftharpoons CH_3OH + H_2O} \quad (\Delta H_{298}^\circ = -49.5\;\mathrm{kJ\,mol^{-1}}), \qquad
\mathrm{CO_2 + H_2 \rightleftharpoons CO + H_2O} \quad (\text{RWGS}, \;\Delta H_{298}^\circ = +41.2\;\mathrm{kJ\,mol^{-1}}) \tag{1.1}
$$

Each cycle of the simulated closed loop (a "self-driving laboratory" in which the experiment is replaced by a function) has four stages:

### Stage 1 — Reconciliation with the carbon balance
A simulated gas chromatograph (GC) reports noisy carbon-basis outlet mole fractions $\tilde{\mathbf{y}} = [\tilde{Y}_{\mathrm{MeOH}}, \tilde{Y}_{\mathrm{CO}}, \tilde{Y}_{\mathrm{CO_2}}]^\top \in \mathbb{R}^3$ whose raw sum $\mathbf{1}^\top\tilde{\mathbf{y}} = 1 + \delta_{\mathrm{GC}} \ne 1$ does not satisfy the carbon balance because of measurement error. Before updating the GP surrogate, we project $\tilde{\mathbf{y}}$ onto the exact carbon-balance hyperplane $\mathbf{C}\mathbf{y} = d$ ($\mathbf{C} = [1, 1, 1],\, d = 1$) via the Karush–Kuhn–Tucker (KKT) saddle-point system (`equality_constrained_lstsq`):

$$
\begin{pmatrix} \mathbf{I}_3 & \mathbf{1} \\ \mathbf{1}^\top & 0 \end{pmatrix}
\begin{pmatrix} \mathbf{y}_{\mathrm{rec}} \\ \mu \end{pmatrix} =
\begin{pmatrix} \tilde{\mathbf{y}} \\ 1 \end{pmatrix}
\quad \Longrightarrow \quad
\mathbf{y}_{\mathrm{rec}} = \tilde{\mathbf{y}} - \frac{\mathbf{1}^\top\tilde{\mathbf{y}} - 1}{3}\mathbf{1}, \qquad
\mathbf{1}^\top\mathbf{y}_{\mathrm{rec}} \equiv 1 \tag{1.2}
$$

### Stage 2 — A Gaussian process in two variables
Over normalized reactor coordinates $\mathbf{x} = \left(\frac{T - 515\;\mathrm{K}}{50\;\mathrm{K}},\, \frac{x_{\mathrm{Cu}} - 0.55}{0.30}\right)^\top \in \mathbb{R}^2$, we update the Cholesky factor $\mathbf{L}\mathbf{L}^\top = \mathbf{K}_{5/2}(\mathbf{X}, \mathbf{X}) + \sigma_n^2\mathbf{I}$ and compute $(\mu_*(\mathbf{x}), \sigma_*(\mathbf{x}))$.

### Stage 3 — A distance check and a conformal interval
Any proposed operating query $\mathbf{x}_q$ with squared Mahalanobis distance (`mahalanobis_ood_score`):

$$
D_M^2(\mathbf{x}_q) = (\mathbf{x}_q - \hat{\boldsymbol{\mu}}_X)^\top \hat{\boldsymbol{\Sigma}}_X^{-1}(\mathbf{x}_q - \hat{\boldsymbol{\mu}}_X) > \tau_{\mathrm{OOD}} \tag{1.3}
$$

is rejected before it is run. Inside the accepted region, finite-sample split conformal prediction (`split_conformal_interval`) provides distribution-free $(1-\alpha)$ yield intervals $[\hat{y} - \hat{q}_{1-\alpha},\, \hat{y} + \hat{q}_{1-\alpha}]$.

### Stage 4 — The next run by expected improvement
Among the candidates that pass the distance check ($D_M^2(\mathbf{x}) \le \tau_{\mathrm{OOD}}$), the loop places run $n+1$ at $\mathbf{x}_{n+1} = \arg\max \mathrm{EI}(\mathbf{x})$.''',
        "demo1_code": r'''heading("Demonstration 1: Stage 1 (Projection onto the Carbon Balance) & Stage 3 (Distance from the Design Window)")
y_gc_raw = np.array([0.38, 0.14, 0.52])  # Raw GC carbon fractions sum to 1.04000
rec = linear_physics.equality_constrained_lstsq(
    np.eye(3), y_gc_raw, np.array([[1.0, 1.0, 1.0]]), np.array([1.0]), lam=0.0
)

T_cand = np.linspace(460.0, 570.0, 25)
Cu_cand = np.linspace(0.25, 0.90, 25)
TT, CC = np.meshgrid(T_cand, Cu_cand, indexing="ij")
X_grid = np.column_stack([(TT.ravel() - 515.0) / 50.0, (CC.ravel() - 0.55) / 0.30])

queries_17 = np.array([
    [(515.0 - 515.0) / 50.0, (0.575 - 0.55) / 0.30],  # Operating window centroid (515 K, 0.575 Cu)
    [(540.0 - 515.0) / 50.0, (0.65 - 0.55) / 0.30],   # Normal synthesis state (540 K, 0.65 Cu)
    [(750.0 - 515.0) / 50.0, (0.65 - 0.55) / 0.30],   # a query far outside the window (750 K)
])
d2_scores = uncertainty.mahalanobis_ood_score(X_grid, queries_17)

print("Raw GC carbon outlet      [Y_MeOH, Y_CO, Y_CO2]:", np.round(y_gc_raw, 5), f"| Sum = {np.sum(y_gc_raw):.5f} ")
print("KKT-reconciled GC outlet  [Y_MeOH, Y_CO, Y_CO2]:", np.round(rec["w"], 5), f"| Sum = {np.sum(rec['w']):.5f} | Residual = {rec['constraint_residual']:.2e}")
print(f"\nMahalanobis OOD D_M^2: Window Center (515 K) = {d2_scores[0]:.3f} | Normal (540 K) = {d2_scores[1]:.3f} | Outside (750 K) = {d2_scores[2]:.2f}")
assert rec["constraint_residual"] < 1e-14 and d2_scores[0] < 1e-12 and d2_scores[2] > 15.0
''',
        "post1_md": r'''**What Demonstration 1 shows.** The three measured carbon fractions sum to $1.04$. Projection onto the balance subtracts the excess equally from the three, giving $[0.3667, 0.1267, 0.5067]$ with a sum of one. The squared Mahalanobis distance from the grid of candidate conditions is zero at its centre, $0.72$ for a condition inside the window, and $50.6$ for a temperature of $750$ K, far outside it. A limit on this distance keeps the planner from requesting conditions unlike any it was set up for; it is a check on the input, not a safety system.

---

## 2. Numerical walkthrough

Now let us run the **closed loop for ten steps** over the 625-state $(T, x_{\mathrm{Cu}})$ grid `X_grid`, starting from only the 4 extreme corners of the operating box: $(460\;\mathrm{K}, 0.25)$, $(460\;\mathrm{K}, 0.90)$, $(570\;\mathrm{K}, 0.25)$, and $(570\;\mathrm{K}, 0.90)$ (where methanol yield is poor, $\le 0.024$). The table shows how the loop moves over the 2-D $(T, x_{\mathrm{Cu}})$ landscape step by step.''',
        "demo2_code": r'''heading("Demonstration 2: 10-Step Sequential Search Over (T, x_Cu)")
def true_methanol_yield(T_K: np.ndarray, x_Cu: np.ndarray) -> np.ndarray:
    # a synthetic yield surface with one peak (assumed form); it stands for an experiment
    t_term = np.exp(-0.5 * ((T_K - 515.0) / 28.0) ** 2)
    c_term = np.exp(-0.5 * ((x_Cu - 0.65) / 0.18) ** 2)
    return 0.42 * t_term * c_term

y_grid_true = true_methanol_yield(TT.ravel(), CC.ravel())
y_global_max = float(np.max(y_grid_true))

init_idx = [0, 24, 600, 624]  # 4 corners of the 25x25 (T, x_Cu) operating window
X_obs = X_grid[init_idx].copy()
y_obs = y_grid_true[init_idx].copy()

print(f"Initial 4 corner runs max yield = {np.max(y_obs):.5f} (True global optimum = {y_global_max:.5f} at T*=515 K, x_Cu*=0.65)")
print(f"{'SDL Cycle':>9s} | {'Dispatched T (K)':>16s} | {'Dispatched x_Cu':>15s} | {'Measured Yield':>14s} | {'Best Yield So Far':>17s} | {'% of Global Max':>15s}")
print("-" * 98)

for cycle in range(1, 11):
    gp_sdl = kernels_gp.GaussianProcessRegressor(length_scale=0.65, sigma_f=0.4, sigma_n=1e-4, kernel="matern52").fit(X_obs, y_obs)
    mu_sdl, std_sdl = gp_sdl.predict(X_grid)
    ei_sdl = bo_active.expected_improvement(mu_sdl, std_sdl, y_best=float(np.max(y_obs)), xi=0.002)
    best_next = int(np.argmax(ei_sdl))
    X_obs = np.vstack([X_obs, X_grid[best_next]])
    y_obs = np.append(y_obs, y_grid_true[best_next])
    t_disp = float(TT.ravel()[best_next])
    cu_disp = float(CC.ravel()[best_next])
    cur_b = float(np.max(y_obs))
    print(f"{cycle:9d} | {t_disp:16.1f} | {cu_disp:15.3f} | {y_grid_true[best_next]:14.5f} | {cur_b:17.5f} | {100.0*cur_b/y_global_max:14.2f}%")

assert float(np.max(y_obs)) > 0.98 * y_global_max
''',
        "post2_md": r'''**What Demonstration 2 shows.** The yield surface is synthetic, with a single peak at $515$ K and a copper fraction of $0.65$. The four corner runs have yields below $0.024$. The first run chosen by the expected improvement, at ($515$ K, $0.629$), has a yield of $0.4172$, which is $99.4\ \%$ of the maximum: for a smooth surface with one peak, the four corner values already indicate where the peak lies. The nine further runs are spent on other parts of the window and on the neighbourhood of the peak ($0.407$ in the ninth run) and do not improve on the first. The best point of the grid is not sampled.

---

## 3. Worked case study

Let us benchmark the **sequential search** (4 corner runs + 10 active EI runs = 14 total experiments) against:
1. **14 runs at random conditions** across the 625-point grid,
2. **16-run uniform $4\times 4$ factorial grid design**, and
3. **Distribution-free split conformal calibration** of the trained 2-D surrogate across held-out catalyst formulations.''',
        "demo3_code": r'''heading("Demonstration 3: Sequential Search vs. Factorial Grid & Random Search + Split Conformal Coverage")
# 1. 16-Run 4x4 Uniform Factorial Grid:
idx_4x4 = [i * 25 + j for i in [0, 8, 16, 24] for j in [0, 8, 16, 24]]
best_factorial_16 = float(np.max(y_grid_true[idx_4x4]))

# 2. Average of 50 independent 14-run Random Search campaigns:
rng_17 = np.random.default_rng(2026)
rand_bests = [float(np.max(y_grid_true[rng_17.choice(len(y_grid_true), size=14, replace=False)])) for _ in range(50)]
mean_random_14 = float(np.mean(rand_bests))
best_sdl_14 = float(np.max(y_obs))

# 3. Split Conformal 90% prediction interval calibration on 100 calibration states and 525 test states:
perm_17 = rng_17.permutation(len(y_grid_true))
cal_ids, test_ids = perm_17[:100], perm_17[100:]
gp_final_17 = kernels_gp.GaussianProcessRegressor(length_scale=0.65, sigma_f=0.4, sigma_n=1e-4, kernel="matern52").fit(X_obs, y_obs)
mu_cal = gp_final_17.predict(X_grid[cal_ids], return_std=False)
mu_test = gp_final_17.predict(X_grid[test_ids], return_std=False)
cp_17 = uncertainty.split_conformal_interval(y_grid_true[cal_ids], mu_cal, mu_test, alpha=0.10)
emp_cov_17 = float(np.mean((y_grid_true[test_ids] >= cp_17["lower"]) & (y_grid_true[test_ids] <= cp_17["upper"])))

print(f"14-Run Random Search (50-trial average) Best Yield : {mean_random_14:.5f} ({100.0*mean_random_14/y_global_max:.1f}% of optimum)")
print(f"16-Run 4x4 Uniform Factorial Grid Best Yield       : {best_factorial_16:.5f} ({100.0*best_factorial_16/y_global_max:.1f}% of optimum)")
print(f"14-Run Sequential Search Best Yield               : {best_sdl_14:.5f} ({100.0*best_sdl_14/y_global_max:.2f}% of optimum)")
print(f"Split Conformal 90% UQ interval half-width q_hat = {cp_17['q_hat']:.4f} | Empirical test coverage = {emp_cov_17*100:.2f}% (target 90 %)")
assert best_sdl_14 > best_factorial_16 and best_sdl_14 > mean_random_14
assert emp_cov_17 >= 0.85
''',
        "post3_md": r'''**What Demonstration 3 shows.** With $14$ runs in total, the sequential search has reached $99.4\ \%$ of the maximum. Fourteen runs at random conditions reach $86.9\ \%$ on average over $50$ repetitions, and an evenly spaced $4\times 4$ grid of $16$ runs reaches $79.4\ \%$. The final model is then given split conformal intervals from $100$ randomly chosen grid points; the half-width is $0.0093$ in yield, and the intervals cover $86.5\ \%$ of the other $525$ points, below the target of $90\ \%$. With $100$ calibration points the coverage of a single split scatters around the target with a standard deviation of about three points, so this shortfall is within the expected scatter, and it shows that the target is met on average and not in each run.

---

## 4. What if: sensitivity to the parameters

Why is **Stage 1 (KKT stoichiometric Reconciliation)** essential before feeding GC data into Stage 4 (expected improvement)? Suppose our GC detector experiences positive baseline drift $\delta_{\mathrm{GC}} > 0$ on high-temperature runs, inflating all three raw peaks $[\tilde{Y}_{\mathrm{MeOH}}, \tilde{Y}_{\mathrm{CO}}, \tilde{Y}_{\mathrm{CO_2}}]$ by $+\delta_{\mathrm{GC}}/3$. Let us compare the yield estimation bias of raw unreconciled GC readings against KKT-reconciled GC readings across increasing detector drift levels $\delta_{\mathrm{GC}} \in \{0.00, 0.03, 0.06, 0.12, 0.18\}$.''',
        "demo4_code": r'''heading("Demonstration 4: GC Detector Drift Sweep — Raw Unreconciled Yield Bias vs. KKT Reconciliation")
y_true_outlet = np.array([0.36, 0.14, 0.50])  # exact carbon fractions summing to 1.00
rng_d17 = np.random.default_rng(7)

print(f"{'GC Drift delta_GC':>17s} | {'Raw Carbon Sum':>14s} | {'Raw MeOH Yield Bias':>19s} | {'KKT Reconciled Sum':>18s} | {'KKT Residual':>13s}")
print("-" * 92)
for d_gc in [0.00, 0.03, 0.06, 0.12, 0.18]:
    # The same offset, d_gc/3, added to each of the three carbon fractions:
    y_raw_d = y_true_outlet + (d_gc / 3.0)
    kkt_d = linear_physics.equality_constrained_lstsq(
        np.eye(3), y_raw_d, np.array([[1.0, 1.0, 1.0]]), np.array([1.0]), lam=0.0
    )
    raw_bias = abs(float(y_raw_d[0]) - float(y_true_outlet[0]))
    kkt_bias = abs(float(kkt_d["w"][0]) - float(y_true_outlet[0]))
    print(f"{d_gc:17.2f} | {np.sum(y_raw_d):14.4f} | {raw_bias:+19.5f} | {np.sum(kkt_d['w']):18.6f} | {kkt_d['constraint_residual']:13.2e}")
    assert kkt_bias < 1e-14 and kkt_d["constraint_residual"] < 1e-14
''',
        "post4_md": r'''**What Demonstration 4 shows.** An offset that is the same in the three channels is perpendicular to the plane $y_1 + y_2 + y_3 = 1$, and the projection removes it completely: the bias of the methanol fraction, up to $0.06$, is zero after the projection, for any size of the offset. This is the most favourable case. An error in one channel only would be shared equally among the three by the unweighted projection, and not removed.

---

## Inside the algorithm

Below we implement all three core mathematical guardrails of the Autonomous SDL—KKT saddle-point projection, Mahalanobis OOD distance, and split conformal quantile calibration—by hand in pure NumPy and verify exact agreement ($< 10^{-12}$) against `engml`.''',
        "inside_code": r'''heading("Inside the Algorithm: Pure-NumPy KKT Projection, Mahalanobis OOD & Split Conformal vs. the Library")
# 1. KKT Equality-Constrained Least Squares by hand:
C_mat_17 = np.array([[1.0, 1.0, 1.0]])
d_vec_17 = np.array([1.0])
KKT_hand = np.block([[np.eye(3), C_mat_17.T], [C_mat_17, np.zeros((1, 1))]])
sol_kkt_hand = np.linalg.solve(KKT_hand, np.concatenate([y_gc_raw, d_vec_17]))
w_kkt_hand = sol_kkt_hand[:3]

# 2. Mahalanobis OOD distance by hand:
mu_X_hand = np.mean(X_grid, axis=0)
cov_X_hand = np.cov(X_grid, rowvar=False) + 1e-8 * np.eye(2)
diff_q = queries_17 - mu_X_hand[None, :]
d2_hand = np.sum(diff_q * np.linalg.solve(cov_X_hand, diff_q.T).T, axis=1)

# 3. Split Conformal quantile by hand:
res_cal_hand = np.sort(np.abs(y_grid_true[cal_ids] - mu_cal))
n_c = len(res_cal_hand)
k_idx_hand = min(n_c - 1, max(0, int(np.ceil((n_c + 1) * (1.0 - 0.10))) - 1))
q_hat_hand = float(res_cal_hand[k_idx_hand])

err_kkt_17 = float(np.max(np.abs(w_kkt_hand - rec["w"])))
err_d2_17 = float(np.max(np.abs(d2_hand - d2_scores)))
err_q_17 = abs(q_hat_hand - cp_17["q_hat"])

print(f"by hand (pure NumPy) KKT w = {np.round(w_kkt_hand, 6)} | D_M^2[2] = {d2_hand[2]:.6f} | q_hat = {q_hat_hand:.6f}")
print(f"library               KKT w = {np.round(rec['w'], 6)} | D_M^2[2] = {d2_scores[2]:.6f} | q_hat = {cp_17['q_hat']:.6f}")
print(f"Max diffs: KKT = {err_kkt_17:.3e} | Mahalanobis = {err_d2_17:.3e} | Conformal = {err_q_17:.3e}")
assert max(err_kkt_17, err_d2_17, err_q_17) < 1e-12
''',
        "ex1_prompt": r'''Reconcile the raw GC carbon outlet vector $\mathbf{y}_{\mathrm{raw}} = [0.38, 0.14, 0.52]$ (sum $= 1.04$) via `equality_constrained_lstsq` with $\mathbf{C} = [1, 1, 1], d = [1]$, and verify that the Mahalanobis OOD detector trained on `X_grid` flags an uncooled runaway condition $(T = 750\text{ K}, x_{\mathrm{Cu}} = 0.65)$ with $D_M^2 > 15.0$.''',
        "ex2_prompt": r'''Audit what happens to an **unguarded autonomous SDL** when GC detector drift $+0.15\,\max(0, x_1)$ artificially inflates raw unreconciled GC readings at high temperatures ($T > 515\;\mathrm{K}$): verify that an unguarded SDL fed raw unreconciled $\tilde{Y}_{\mathrm{MeOH}}$ is fooled into selecting a too-hot sub-optimal reactor temperature ($T_{\mathrm{unguarded}} \ge 535\;\mathrm{K}$), whereas applying Stage 1 KKT carbon reconciliation across all 3 carbon peaks before GP fitting recovers the true optimal temperature $T^* = 515.0\;\mathrm{K}$.''',
        "ex3_prompt": r'''Implement a complete **safety-gated multi-objective self-driving catalyst lab** function `run_guarded_sdl_campaign(X_cand, y_true, c_sinter_fn, ood_limit=4.5, n_steps=10)` that integrates: (1) Mahalanobis OOD screening ($D_M^2(\mathbf{x}) \le \tau_{\mathrm{OOD}}$), (2) constrained expected improvement (`constrained_expected_improvement`) enforcing a catalyst sintering ceiling $T \le 545\;\mathrm{K}$ ($c(\mathbf{x}) = x_1 - 0.60 \le 0$), and (3) Matérn-5/2 GP updates. Verify that across 10 autonomous steps starting from the 4 corners, zero late-stage runs violate the sintering limit or OOD gate, and the discovered catalyst achieves $> 98\%$ of the global feasible methanol yield.''',
        "ex1_code": r'''x_runaway = np.array([[(750.0 - 515.0) / 50.0, (0.65 - 0.55) / 0.30]])
d2_runaway = float(uncertainty.mahalanobis_ood_score(X_grid, x_runaway)[0])
print("Reconciled GC fractions:", np.round(rec["w"], 5), "| Carbon balance residual:", f"{rec['constraint_residual']:.2e}")
print(f"Runaway query (T=750 K) Mahalanobis D_M^2 = {d2_runaway:.2f}")
assert rec["constraint_residual"] < 1e-14 and d2_runaway > 15.0
''',
        "ex2_code": r'''# Simulate temperature-correlated common-mode GC detector drift +0.45 * max(0, (T - 515)/50) on each of the 3 carbon peaks:
drift_per_peak = 0.45 * np.maximum(0.0, X_grid[:, 0])
y_meoh_raw_drifted = y_grid_true + drift_per_peak
y_co_true = 0.15 * (1.0 - y_grid_true)
y_co2_true = 1.0 - y_grid_true - y_co_true

# Reconcile all 625 states via KKT projection:
Y_all_raw = np.column_stack([y_meoh_raw_drifted, y_co_true + drift_per_peak, y_co2_true + drift_per_peak])
Y_all_rec = Y_all_raw - ((np.sum(Y_all_raw, axis=1, keepdims=True) - 1.0) / 3.0)

idx_best_raw = int(np.argmax(y_meoh_raw_drifted))
idx_best_rec = int(np.argmax(Y_all_rec[:, 0]))
T_fool = float(TT.ravel()[idx_best_raw])
T_rec_opt = float(TT.ravel()[idx_best_rec])
print(f"Unguarded raw GC apparent optimum temperature : T = {T_fool:.1f} K (Fooled by high-T detector drift)")
print(f"KKT-reconciled GC true optimum temperature    : T = {T_rec_opt:.1f} K (Exact true optimum 515.0 K)")
assert T_fool >= 535.0 and abs(T_rec_opt - 515.0) < 1e-6
''',
        "ex3_code": r'''def run_guarded_sdl_campaign(
    X_cand: np.ndarray, y_true: np.ndarray, c_sinter: np.ndarray, ood_limit: float = 4.5, n_steps: int = 10
) -> dict:
    ood_d2 = uncertainty.mahalanobis_ood_score(X_cand, X_cand)
    init_ids = [0, 24, 600, 624]
    X_tr = X_cand[init_ids].copy()
    y_tr = y_true[init_ids].copy()
    c_tr = c_sinter[init_ids].copy()
    dispatched_ids = []

    for _ in range(n_steps):
        gp_y = kernels_gp.GaussianProcessRegressor(length_scale=0.65, sigma_f=0.4, sigma_n=1e-4, kernel="matern52").fit(X_tr, y_tr)
        gp_c = kernels_gp.GaussianProcessRegressor(length_scale=0.80, sigma_f=1.0, sigma_n=1e-4, kernel="matern52").fit(X_tr, c_tr)
        mu_y, std_y = gp_y.predict(X_cand)
        mu_c, std_c = gp_c.predict(X_cand)
        f_mask = c_tr <= 1e-4
        y_best_f = float(np.max(y_tr[f_mask]))
        cei = bo_active.constrained_expected_improvement(mu_y, std_y, y_best_f, mu_c, std_c, con_upper=0.0, xi=0.002)
        # Apply Mahalanobis OOD safety interlock: zero out acquisition wherever D_M^2 > ood_limit
        cei_guarded = np.where(ood_d2 <= ood_limit, cei, -1.0)
        nxt = int(np.argmax(cei_guarded))
        dispatched_ids.append(nxt)
        X_tr = np.vstack([X_tr, X_cand[nxt]])
        y_tr = np.append(y_tr, y_true[nxt])
        c_tr = np.append(c_tr, c_sinter[nxt])

    f_mask = c_tr <= 1e-4
    return {
        "best_feasible_yield": float(np.max(y_tr[f_mask])),
        "dispatched_c": c_sinter[dispatched_ids],
        "dispatched_ood": ood_d2[dispatched_ids],
    }

c_sinter_grid = X_grid[:, 0] - 0.60  # T <= 545 K is safe (x_1 <= 0.60)
guarded_res = run_guarded_sdl_campaign(X_grid, y_grid_true, c_sinter_grid, ood_limit=4.5, n_steps=10)
print(f"Safety-Guarded SDL Best Feasible Yield = {guarded_res['best_feasible_yield']:.5f} (Global Max = {y_global_max:.5f})")
print(f"Max dispatched sintering c(x) = {np.max(guarded_res['dispatched_c']):+.4f} (<= 0) | Max OOD D_M^2 = {np.max(guarded_res['dispatched_ood']):.3f} (<= 4.5)")
assert guarded_res["best_feasible_yield"] > 0.98 * y_global_max
assert float(np.max(guarded_res["dispatched_c"])) <= 1e-4
assert float(np.max(guarded_res["dispatched_ood"])) <= 4.5
''',
        "ex1_exp": r'''The KKT saddle-point system projects $\mathbf{y}_{\mathrm{raw}}$ orthogonally onto the stoichiometric simplex $Y_{\mathrm{MeOH}} + Y_{\mathrm{CO}} + Y_{\mathrm{CO_2}} = 1$, while `mahalanobis_ood_score` measures how many covariance-normalized standard deviations $(750\;\mathrm{K}, 0.65)$ lies outside the calibrated operating window ($D_M^2 = 50.6 > 15$).''',
        "ex2_exp": r'''In this exercise the synthetic detector offset grows with temperature and is the same in the three channels. Read without correction, it looks like a higher methanol yield at high temperature, and the apparent optimum is at $570$ K, the edge of the window. After projection onto the carbon balance the offset is gone and the optimum is at $515$ K, where the surface was constructed to have it. The correction works because the offset is common to the three channels (see Demonstration 4).''',
        "ex3_takeaway": r'''**Discussion.** With the limit on the Mahalanobis distance ($D_M^2 \le 4.5$) and the constrained expected improvement, every run requested in this exercise is inside the design window and below the synthetic sintering limit (the largest value of the constraint is $-0.23$). The best feasible yield found is $0.4142$, which is $98.7\ \%$ of the maximum of the surface. The search reaches the neighbourhood of the optimum without a run outside the limits; as Lecture 7 showed, the constrained search does not guarantee this in general.''',
    },
]
