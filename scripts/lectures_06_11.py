"""Text and code of lectures 06 to 11, as plain data for scripts/build_notebooks.py."""

LECTURES_06_11 = [
    {
        "num": r'''06''',
        "slug": r'''06_active_phase_boundary_and_level_set_discovery''',
        "title": r'''6. Locating a boundary: the straddle design''',
        "hook": r'''Sometimes the question is not where a response is largest, and is where it crosses a threshold: the temperature at which a catalyst lights off, the composition at which a mixture separates. The straddle design scores a candidate point by its uncertainty minus the distance of its predicted value from the threshold, and so places runs near the boundary. The lecture compares it with a design that reduces the uncertainty everywhere, in one and two dimensions.''',
        "objectives": [
            r'''State the problem of locating the set where a response equals a threshold.''',
            r'''Show that the straddle score (`bo_active.straddle_level_set_acquisition`) is positive exactly when the threshold lies inside the 95 % interval of the prediction.''',
            r'''Compare the straddle design with a design that maximizes the predictive variance.''',
            r'''Examine the weight of the uncertainty in the score, and map a boundary in two dimensions.''',
        ],
        "theory_md": r'''## 1. Principles and governing equations

In phase-diagram mapping and reactor stability analysis, a phase boundary or critical operating contour is defined as the **level set** of a continuous physical property $f(\mathbf{x})$ at threshold $\tau$:

$$
\mathcal{S}_\tau = \left\{\mathbf{x} \in \mathcal{X} \;:\; f(\mathbf{x}) = \tau\right\} \tag{1.1}
$$

Examples include:
- **Spinodal stability boundary:** $f(T, \phi) = \left(\frac{\partial^2 \Delta G_{\mathrm{mix}}}{\partial \phi^2}\right)_{T,P} = 0$ ($\tau = 0$).
- **Catalyst light-off threshold:** $f(T) = X_{\mathrm{CO}}(T) = 0.50$ ($\tau = 0.50$, temperature of $50\%$ conversion $T_{50}$).

At any candidate state $\mathbf{x}$, a Gaussian process posterior $f(\mathbf{x}) \sim \mathcal{N}(\mu_*(\mathbf{x}), \sigma_*^2(\mathbf{x}))$ induces a $(1-\alpha)$ credible interval $[\mu_*(\mathbf{x}) - \beta\sigma_*(\mathbf{x}),\, \mu_*(\mathbf{x}) + \beta\sigma_*(\mathbf{x})]$ (where $\beta = 1.96$ for $95\%$ confidence). **Bryan et al. (2005)** defined the **straddle acquisition function** as:

$$
a_{\mathrm{straddle}}(\mathbf{x}; \tau, \beta) = \beta\,\sigma_*(\mathbf{x}) - |\mu_*(\mathbf{x}) - \tau| \tag{1.2}
$$

Eq. (1.2) has a simple reading:
1. **Not yet classified ($a_{\mathrm{straddle}}(\mathbf{x}) > 0$):** $|\mu_*(\mathbf{x}) - \tau| < \beta\sigma_*(\mathbf{x})$, meaning the threshold $\tau$ sits **inside** the $\pm\beta\sigma_*$ confidence band—we cannot yet classify with $95\%$ confidence whether $f(\mathbf{x}) > \tau$ or $f(\mathbf{x}) < \tau$.
2. **Classified ($a_{\mathrm{straddle}}(\mathbf{x}) < 0$):** $|\mu_*(\mathbf{x}) - \tau| > \beta\sigma_*(\mathbf{x})$, meaning the entire confidence band lies strictly above or strictly below $\tau$.
3. **Largest on the estimated boundary ($\mu_*(\mathbf{x}) = \tau$):** $a_{\mathrm{straddle}}(\mathbf{x}) = \beta\sigma_*(\mathbf{x})$, prioritizing uncertain points right on the estimated phase boundary.''',
        "demo1_code": r'''heading("Demonstration 1: Geometry of Bryan's Straddle Heuristic vs. 95% Credible Intervals")
tau_0 = 0.50
beta_0 = 1.96
candidates_6 = [
    ("Deep in Phase A (mu=0.05, std=0.08)", 0.05, 0.08),
    ("Deep in Phase B (mu=0.95, std=0.10)", 0.95, 0.10),
    ("Near boundary, well-resolved (mu=0.49, std=0.02)", 0.49, 0.02),
    ("On boundary, high uncertainty (mu=0.50, std=0.22)", 0.50, 0.22),
    ("Unexplored region, huge UQ (mu=0.25, std=0.35)", 0.25, 0.35),
]

print(f"{'Candidate State':48s} | {'95% CI [L, U]':>17s} | {'Straddles tau?':>14s} | {'a_straddle':>10s}")
print("-" * 98)
for label_c, m_c, s_c in candidates_6:
    ci_l, ci_u = m_c - beta_0 * s_c, m_c + beta_0 * s_c
    straddles = (ci_l <= tau_0 <= ci_u)
    a_val = float(bo_active.straddle_level_set_acquisition(np.array([m_c]), np.array([s_c]), threshold=tau_0, beta=beta_0)[0])
    print(f"{label_c:48s} | [{ci_l:6.3f}, {ci_u:6.3f}] | {str(straddles):>14s} | {a_val:+10.5f}")
    assert (a_val >= 0.0) == straddles
''',
        "post1_md": r'''**What Demonstration 1 shows.** In all five rows the straddle score $1.96\,\sigma_* - |\mu_* - \tau|$ is positive exactly when the $95\ \%$ interval $[\mu_* - 1.96\sigma_*,\ \mu_* + 1.96\sigma_*]$ contains the threshold $\tau = 0.5$. The score is largest where the model is uncertain and its mean is near the threshold (fourth row, $0.431$), and also where the uncertainty alone is very large (fifth row, $0.436$); it is negative where the model is confident that the point is on one side.

---

## 2. Numerical walkthrough

The response is a synthetic light-off curve, $f(x) = [1 + \exp(-14(x - 0.62))]^{-1}$, which crosses the threshold $\tau = 0.5$ at $x_{\mathrm{crit}} = 0.62$. Three runs have been made, at $x = 0$, $0.5$ and $1$. The straddle score is compared with the predictive standard deviation at the middle of the two gaps.''',
        "demo2_code": r'''heading("Demonstration 2: Step-by-Step Comparison — Straddle vs. Space-Filling after 3 Points")
x_domain = np.linspace(0.0, 1.0, 401)
f_lightoff = lambda x: 1.0 / (1.0 + np.exp(-14.0 * (x - 0.620)))
tau_target, x_crit_true = 0.50, 0.620

X_3pt = np.array([0.0, 0.50, 1.0])
y_3pt = f_lightoff(X_3pt)
gp_3pt = kernels_gp.GaussianProcessRegressor(length_scale=0.22, sigma_f=1.0, sigma_n=1e-5, kernel="matern52").fit(X_3pt, y_3pt)
mu_3p, std_3p = gp_3pt.predict(x_domain)

score_strad = bo_active.straddle_level_set_acquisition(mu_3p, std_3p, threshold=tau_target, beta=1.96)
x_next_strad = float(x_domain[int(np.argmax(score_strad))])
x_next_var = float(x_domain[int(np.argmax(std_3p[:200]))])  # left gap midpoint is equally max-variance

print(f"Observed at x = [0.0, 0.50, 1.0]: y = {np.round(y_3pt, 4)} (crossing is strictly inside [0.50, 1.0])")
print(f"Straddle score at left gap midpoint  (x=0.25): {score_strad[100]:+.4f} (mu={mu_3p[100]:.3f} far from 0.50)")
print(f"Straddle score at right gap midpoint (x=0.75): {score_strad[300]:+.4f} (mu={mu_3p[300]:.3f} near 0.50)")
print(f"Next experiment selected by Straddle: x_next = {x_next_strad:.4f} (True boundary = {x_crit_true:.4f})")
assert score_strad[300] > score_strad[100] + 0.30 and 0.60 <= x_next_strad <= 0.78
''',
        "post2_md": r'''**What Demonstration 2 shows.** Three points have been measured, and the response crosses $0.5$ somewhere between $x = 0.5$ and $x = 1$. At the middle of the left gap the posterior mean is $0.04$, far from the threshold, and the score is $1.10$; at the middle of the right gap the mean is $0.47$ and the score is $1.53$. The next run is placed at $x = 0.7625$, in the right gap (the true crossing is at $0.62$). A design that looks at the variance alone could not tell the two gaps apart, because the variance does not depend on the measured values.

---

## 3. Worked case study

Let us run an 8-experiment active phase-boundary discovery campaign using Bryan's Straddle heuristic on the catalyst light-off curve $f(x)$ and compare both the boundary localization error $|\hat{x}_{\mathrm{crit}} - x_{\mathrm{crit}}|$ and the full-domain phase classification accuracy against 8-point space-filling variance sampling.''',
        "demo3_code": r'''heading("Demonstration 3: 8-Point Active Straddle Campaign vs. Space-Filling Variance Campaign")
def run_boundary_campaign(sharp_fn, tau_v: float, use_straddle: bool, ell_v: float = 0.22) -> dict:
    X_c = np.array([0.0, 1.0])
    y_c = sharp_fn(X_c)
    for step in range(6):
        gp_c = kernels_gp.GaussianProcessRegressor(length_scale=ell_v, sigma_f=1.0, sigma_n=1e-5, kernel="matern52").fit(X_c, y_c)
        mu_c, std_c = gp_c.predict(x_domain)
        acq = bo_active.straddle_level_set_acquisition(mu_c, std_c, threshold=tau_v, beta=1.96) if use_straddle else std_c
        xn = float(x_domain[int(np.argmax(acq))])
        X_c = np.append(X_c, xn)
        y_c = np.append(y_c, sharp_fn(np.array([xn]))[0])
    gp_f = kernels_gp.GaussianProcessRegressor(length_scale=ell_v, sigma_f=1.0, sigma_n=1e-5, kernel="matern52").fit(X_c, y_c)
    mu_f, std_f = gp_f.predict(x_domain)
    x_est = float(x_domain[int(np.argmin(np.abs(mu_f - tau_v)))])
    return {"X": X_c, "y": y_c, "x_est": x_est, "mu": mu_f, "std": std_f}

res_strad_lo = run_boundary_campaign(f_lightoff, tau_target, use_straddle=True, ell_v=0.22)
res_space_lo = run_boundary_campaign(f_lightoff, tau_target, use_straddle=False, ell_v=0.22)

err_strad_lo = abs(res_strad_lo["x_est"] - x_crit_true)
err_space_lo = abs(res_space_lo["x_est"] - x_crit_true)
print("Straddle sampled x :", np.round(res_strad_lo["X"], 4))
print("Space-fill sampled x:", np.round(res_space_lo["X"], 4))
print(f"True light-off x_crit = {x_crit_true:.4f} | Straddle error = {err_strad_lo:.4e} | Space-fill error = {err_space_lo:.4e}")
assert err_strad_lo < 5e-3 and err_strad_lo <= err_space_lo
''',
        "post3_md": r'''**What Demonstration 3 shows.** After eight runs the straddle design locates the crossing at $x = 0.62$ to within the resolution of the grid, and the design that maximizes the variance to within one grid step ($0.0025$). In this one-dimensional example with $\beta = 1.96$ the two designs sample similar points, and the difference between them is small. The straddle design places its third run on the side where the crossing is ($0.7525$ against $0.5$) and one run next to it ($0.6225$); the advantage of concentrating runs near a boundary is larger in two or more dimensions, where a boundary is a curve or a surface and most of the domain is far from it.

---

## 4. What if: sensitivity to the parameters

The weight $\beta$ of the uncertainty in the score, $a_{\mathrm{straddle}} = \beta\sigma_* - |\mu_* - \tau|$, sets the balance between sampling near the estimated boundary (small $\beta$) and sampling where the model is uncertain (large $\beta$). It is varied over $\{0.2, 0.8, 1.96, 6, 50\}$ on a sharper synthetic transition, $f(x) = \tanh(25(x - 0.713))$ with $\tau = 0$.''',
        "demo4_code": r'''heading("Demonstration 4: Sweeping Straddle Exploration Parameter beta on a Sharp Synthetic Boundary")
f_sharp = lambda x: np.tanh(25.0 * (x - 0.713))
x_true_0 = 0.713

print(f"{'Straddle beta':>13s} | {'Estimated x_crit':>16s} | {'Boundary Error':>14s} | {'Classification Acc (%)':>22s}")
print("-" * 74)
true_phase = (f_sharp(x_domain) >= 0.0)
errs_beta = {}
for b_val in [0.2, 0.8, 1.96, 6.0, 50.0]:
    X_b = np.array([0.0, 1.0])
    y_b = f_sharp(X_b)
    for _ in range(6):
        gp_b = kernels_gp.GaussianProcessRegressor(length_scale=0.18, sigma_f=1.0, sigma_n=1e-5, kernel="matern52").fit(X_b, y_b)
        mu_b, std_b = gp_b.predict(x_domain)
        acq_b = bo_active.straddle_level_set_acquisition(mu_b, std_b, threshold=0.0, beta=b_val)
        xn_b = float(x_domain[int(np.argmax(acq_b))])
        X_b = np.append(X_b, xn_b)
        y_b = np.append(y_b, f_sharp(np.array([xn_b]))[0])
    gp_bf = kernels_gp.GaussianProcessRegressor(length_scale=0.18, sigma_f=1.0, sigma_n=1e-5, kernel="matern52").fit(X_b, y_b)
    mu_bf, _ = gp_bf.predict(x_domain)
    x_e = float(x_domain[int(np.argmin(np.abs(mu_bf)))])
    err_b = abs(x_e - x_true_0)
    acc_b = 100.0 * float(np.mean((mu_bf >= 0.0) == true_phase))
    errs_beta[b_val] = err_b
    print(f"{b_val:13.2f} | {x_e:16.4f} | {err_b:14.5f} | {acc_b:21.2f}%")

assert errs_beta[1.96] < 0.005 and errs_beta[1.96] < errs_beta[50.0] / 3.0
''',
        "post4_md": r'''**What Demonstration 4 shows.** The boundary of this synthetic example is sharper. With $\beta = 0.2$ and $0.8$ the error of the estimated boundary is $0.0005$, with $\beta = 1.96$ it is $0.002$, with $\beta = 6$ it is $0.008$, and with $\beta = 50$, where the score is practically the standard deviation alone, it is $0.066$ and $6.5\ \%$ of the grid is assigned to the wrong side. Here a smaller weight on the uncertainty does better than the conventional $1.96$. A very small $\beta$ carries its own risk, of never looking for a second boundary, which this example with a single crossing does not show.

---

## Inside the algorithm

Below we implement `straddle_level_set_acquisition` by hand in pure NumPy and verify exact agreement ($< 10^{-12}$) against `engml_3_frontier.bo_active.straddle_level_set_acquisition`.''',
        "inside_code": r'''heading("Inside the Algorithm: Pure-NumPy Straddle Level-Set Acquisition vs. the Library (bo_active)")
mu_s6 = np.array([-0.40, -0.05, 0.00, 0.12, 0.65])
std_s6 = np.array([0.10, 0.18, 0.25, 0.15, 0.30])
tau_s6, beta_s6 = 0.00, 1.96

# By hand (pure NumPy):
strad_hand = beta_s6 * std_s6 - np.abs(mu_s6 - tau_s6)
# Library:
strad_lib = bo_active.straddle_level_set_acquisition(mu_s6, std_s6, threshold=tau_s6, beta=beta_s6)

print("by hand (pure NumPy) a_straddle:", np.round(strad_hand, 8))
print("library               a_straddle:", np.round(strad_lib, 8))
diff_strad = float(np.max(np.abs(strad_hand - strad_lib)))
print(f"Max |strad_hand - strad_lib| = {diff_strad:.3e}")
assert diff_strad < 1e-12
''',
        "ex1_prompt": r'''Compare the 8-point Straddle campaign against an 8-point pure space-filling campaign (which picks $\arg\max \sigma_*(x)$ at each step) on the sharp phase transition $f(x) = \tanh(25(x - 0.713))$ with threshold $\tau = 0.0$, and verify that Straddle locates $x_{\mathrm{crit}} = 0.713$ with $< 1/3$ the boundary location error of pure variance sampling.''',
        "ex2_prompt": r'''Audit why standard expected improvement (`expected_improvement`) is the wrong acquisition function for phase-boundary mapping: run an 8-point expected improvement campaign on `f_sharp` starting from $X_0 = \{0.0, 1.0\}$ and verify that EI clusters points near the upper plateau $x \in [0.85, 1.0]$ where $f(x) \approx +1$, resulting in $> 5\times$ worse boundary localization error at $f(x) = 0$ than Bryan's Straddle.''',
        "ex3_prompt": r'''Implement a 2-D active phase-diagram mapper `map_2d_spinodal_boundary(n_steps=12)` for a synthetic temperature–composition free-energy curvature field $f(x_1, x_2) = (x_1 - 0.5)^2 + (x_2 - 0.5)^2 - 0.30^2$ on $[0, 1]^2$ (whose spinodal boundary $f(x_1, x_2) = 0$ is a circle of radius $R = 0.30$ centered at $(0.5, 0.5)$). Starting from the 4 corners of $[0, 1]^2$ plus the center $(0.5, 0.5)$, use `straddle_level_set_acquisition` on a $21\times 21$ candidate grid for 12 steps and verify that the two-phase classification accuracy across all 441 grid states exceeds $95\%$.''',
        "ex1_code": r'''res_st_sharp = run_boundary_campaign(f_sharp, 0.0, use_straddle=True, ell_v=0.18)
res_sp_sharp = run_boundary_campaign(f_sharp, 0.0, use_straddle=False, ell_v=0.18)
err_st = abs(res_st_sharp["x_est"] - x_true_0)
err_sp = abs(res_sp_sharp["x_est"] - x_true_0)
print(f"Sharp boundary location error: Straddle = {err_st:.5f} | Space-filling variance = {err_sp:.5f}")
assert err_st < 0.005 and err_st < err_sp / 3.0
''',
        "ex2_code": r'''X_ei_6 = np.array([0.0, 1.0])
y_ei_6 = f_sharp(X_ei_6)
for _ in range(6):
    gp_e6 = kernels_gp.GaussianProcessRegressor(length_scale=0.18, sigma_f=1.0, sigma_n=1e-5, kernel="matern52").fit(X_ei_6, y_ei_6)
    mu_e6, std_e6 = gp_e6.predict(x_domain)
    ei_6 = bo_active.expected_improvement(mu_e6, std_e6, y_best=float(np.max(y_ei_6)), xi=0.01)
    xn_e6 = float(x_domain[int(np.argmax(ei_6))])
    X_ei_6 = np.append(X_ei_6, xn_e6)
    y_ei_6 = np.append(y_ei_6, f_sharp(np.array([xn_e6]))[0])

gp_ef6 = kernels_gp.GaussianProcessRegressor(length_scale=0.18, sigma_f=1.0, sigma_n=1e-5, kernel="matern52").fit(X_ei_6, y_ei_6)
mu_ef6, _ = gp_ef6.predict(x_domain)
err_ei_boundary = abs(float(x_domain[int(np.argmin(np.abs(mu_ef6)))]) - x_true_0)
print(f"Expected Improvement boundary error at f(x)=0: {err_ei_boundary:.5f} vs Straddle error: {err_st:.5f}")
assert err_ei_boundary > 5.0 * err_st
''',
        "ex3_code": r'''def map_2d_spinodal_boundary(n_steps: int = 12) -> dict:
    g1 = np.linspace(0.0, 1.0, 21)
    G1, G2 = np.meshgrid(g1, g1, indexing="ij")
    X_2d_grid = np.column_stack([G1.ravel(), G2.ravel()])
    f_spinodal = lambda X: ((X[:, 0] - 0.5) ** 2) + ((X[:, 1] - 0.5) ** 2) - (0.30 ** 2)
    y_true_grid = f_spinodal(X_2d_grid)

    init_ids = [0, 20, 220, 420, 440]  # 4 corners + center (0.5, 0.5)
    X_tr = X_2d_grid[init_ids].copy()
    y_tr = y_true_grid[init_ids].copy()

    for _ in range(n_steps):
        gp_2d = kernels_gp.GaussianProcessRegressor(length_scale=0.32, sigma_f=0.5, sigma_n=1e-5, kernel="matern52").fit(X_tr, y_tr)
        mu_2d, std_2d = gp_2d.predict(X_2d_grid)
        strad_2d = bo_active.straddle_level_set_acquisition(mu_2d, std_2d, threshold=0.0, beta=1.96)
        next_id = int(np.argmax(strad_2d))
        X_tr = np.vstack([X_tr, X_2d_grid[next_id]])
        y_tr = np.append(y_tr, y_true_grid[next_id])

    gp_fin = kernels_gp.GaussianProcessRegressor(length_scale=0.32, sigma_f=0.5, sigma_n=1e-5, kernel="matern52").fit(X_tr, y_tr)
    mu_fin, _ = gp_fin.predict(X_2d_grid)
    acc = float(np.mean((mu_fin >= 0.0) == (y_true_grid >= 0.0)))
    return {"accuracy": acc, "X_sampled": X_tr}

spin_res = map_2d_spinodal_boundary(n_steps=12)
print(f"2-D Spinodal phase diagram classification accuracy (17 total runs over 441 grid states): {spin_res['accuracy']*100:.2f}%")
assert spin_res["accuracy"] > 0.95
''',
        "ex1_exp": r'''The standard deviation depends on where the runs are and not on what they measured, so the design that maximizes it spreads its eight runs evenly over $[0, 1]$. The straddle design places more of them near the crossing. On this sharp transition the boundary is located to $0.002$ by the straddle design and to $0.0155$ by the other, about eight times worse.''',
        "ex2_exp": r'''Expected Improvement rewards points that exceed $y_{\mathrm{best}} = f(1.0) = +1.0$. Because the phase transition occurs at $f(x_{\mathrm{crit}}) = 0.0 < y_{\mathrm{best}}$, EI ignores the zero-crossing region once it discovers that $f(x) > 0$ for $x > 0.75$.''',
        "ex3_takeaway": r'''**Discussion.** Starting from the 4 single-phase corners ($f > 0$) and the unstable two-phase center ($f < 0$), the straddle design places its $12$ further runs near the circular boundary of radius $0.30$ (a synthetic two-phase region), and the model then assigns $99.1\ \%$ of the $441$ grid points to the correct side, from $17$ runs, under $4\ \%$ of the grid.''',
    },
    {
        "num": r'''07''',
        "slug": r'''07_batch_and_constrained_bayesian_optimization''',
        "title": r'''7. Batches of experiments and constraints''',
        "hook": r'''Laboratories often run several experiments at once, and most have conditions that must not be exceeded. Choosing the best few points of an acquisition function gives a batch of nearly identical runs; the Kriging-believer rule spreads them out. A constraint that is itself unknown can be modelled by a second Gaussian process, and the expected improvement multiplied by the probability of feasibility. The lecture shows both, and shows that the constrained search still proposes some infeasible runs.''',
        "objectives": [
            r'''State the constrained expected improvement (`bo_active.constrained_expected_improvement`) with separate models for the objective and the constraint.''',
            r'''Check its limits for a candidate that is certainly feasible or certainly infeasible.''',
            r'''Choose a batch of runs by the Kriging-believer rule and compare it with the best few points of the acquisition function.''',
            r'''Run a constrained search and count the infeasible runs it proposes.''',
        ],
        "theory_md": r'''## 1. Principles and governing equations

### 1.1 Constrained expected improvement (Gardner et al., 2014)
Consider maximizing a process objective $f(\mathbf{x})$ (e.g., space-time yield) subject to an unknown experimental safety or quality constraint $c(\mathbf{x}) \le c_{\max}$ (e.g., reactor hot-spot exotherm $\Delta T_{\mathrm{exo}}(\mathbf{x}) \le 40\;\mathrm{K}$). Fitting independent Gaussian processes $f(\mathbf{x}) \sim \mathcal{N}(\mu_f(\mathbf{x}), \sigma_f^2(\mathbf{x}))$ and $c(\mathbf{x}) \sim \mathcal{N}(\mu_c(\mathbf{x}), \sigma_c^2(\mathbf{x}))$, the posterior **probability of feasibility** is:

$$
\mathbb{P}\!\left(c(\mathbf{x}) \le c_{\max}\right) = \Phi\!\left(\frac{c_{\max} - \mu_c(\mathbf{x})}{\sigma_c(\mathbf{x})}\right) \tag{1.1}
$$

Let $y_{\mathrm{best}}^{\mathrm{feas}} = \max\{y_i : c_i \le c_{\max}\}$ denote the best **feasible** objective value observed so far. **Constrained expected improvement ($\mathrm{cEI}$)** weights the expected improvement over $y_{\mathrm{best}}^{\mathrm{feas}}$ by the probability of feasibility:

$$
\mathrm{cEI}(\mathbf{x}) = \mathrm{EI}_f\!\left(\mathbf{x};\, y_{\mathrm{best}}^{\mathrm{feas}}\right)\cdot \Phi\!\left(\frac{c_{\max} - \mu_c(\mathbf{x})}{\sigma_c(\mathbf{x})}\right) \tag{1.2}
$$

### 1.2 Kriging believer parallel batch selection (Ginsbourger et al., 2010)
Recall from Eq. (1.3) of Lecture 1 a property of Gaussian processes: the posterior variance

$$
\sigma_*^2(\mathbf{x}_* \mid \mathbf{X}) = k(\mathbf{x}_*, \mathbf{x}_*) - \mathbf{k}_*^\top(\mathbf{K}(\mathbf{X}, \mathbf{X}) + \sigma_n^2\mathbf{I})^{-1}\mathbf{k}_* \tag{1.3}
$$

depends **only on the measurement locations $\mathbf{X}$** and **not on the measured outcomes $\mathbf{y}$**. Therefore, as soon as we assign Well #1 of a parallel $B$-well plate to $\mathbf{x}_{b,1} = \arg\max \mathrm{EI}(\mathbf{x})$, we already know exactly how the variance $\sigma_*(\mathbf{x})$ will collapse around $\mathbf{x}_{b,1}$ once Well #1 is measured. The **Kriging believer** algorithm temporarily takes the predicted mean as if it had been measured, $y_{\mathrm{halluc},1} = \mu_*(\mathbf{x}_{b,1})$, appends $(\mathbf{x}_{b,1}, y_{\mathrm{halluc},1})$ to the virtual training set, refits the Cholesky factor, and selects Well #2 $\mathbf{x}_{b,2}$ where the updated acquisition function peaks.''',
        "demo1_code": r'''heading("Demonstration 1: Constrained Expected Improvement Across Feasibility Regimes")
yb_feas = 0.80
con_limit = 0.0  # c(x) <= 0 is safe

cands_7 = [
    ("Safe & high yield (mu_f=0.95, mu_c=-0.40, std_c=0.05)", 0.95, 0.12, -0.40, 0.05),
    ("On safety boundary (mu_f=0.95, mu_c= 0.00, std_c=0.10)", 0.95, 0.12,  0.00, 0.10),
    ("Moderately unsafe  (mu_f=1.10, mu_c=+0.15, std_c=0.10)", 1.10, 0.12, +0.15, 0.10),
    ("Certifiably unsafe (mu_f=1.30, mu_c=+0.50, std_c=0.00)", 1.30, 0.12, +0.50, 0.00),
]

print(f"{'Candidate State':53s} | {'Unconstrained EI':>16s} | {'P(c <= 0)':>10s} | {'Constrained cEI':>15s}")
print("-" * 102)
for lbl, mf, sf, mc, sc in cands_7:
    ei_u = float(bo_active.expected_improvement(np.array([mf]), np.array([sf]), y_best=yb_feas, xi=0.01)[0])
    cei_v = float(bo_active.constrained_expected_improvement(
        np.array([mf]), np.array([sf]), yb_feas, np.array([mc]), np.array([sc]), con_upper=con_limit, xi=0.01
    )[0])
    p_f = cei_v / max(ei_u, 1e-15)
    print(f"{lbl:53s} | {ei_u:16.6f} | {p_f:10.5f} | {cei_v:15.6f}")

assert cei_v == 0.0, "Constrained EI must vanish identically when constraint violation is certain!"
''',
        "post1_md": r'''**What Demonstration 1 shows.** The constrained expected improvement is the expected improvement multiplied by the probability that the constraint $c \le 0$ is satisfied. The fourth candidate has the largest expected improvement ($0.490$) and is known to violate the constraint ($\mu_c = 0.5$, $\sigma_c = 0$), so its constrained value is zero. The second, on the boundary, keeps half of its value, and the third, probably infeasible, keeps $6.7\ \%$.

---

## 2. Numerical walkthrough

Now let us contrast **naive top-$B$ Ranking** (picking the $B = 3$ highest grid values of $\mathrm{EI}(x)$ from a single posterior) against **Kriging believer hallucination** (sequentially hallucinating $y_{\mathrm{virt}} = \mu_*(x_{b,k})$ and updating the Cholesky variance after each well assignment) on a 250-point temperature grid `x_cand`.''',
        "demo2_code": r'''heading("Demonstration 2: Designing a 3-Well Parallel Plate — Naive Top-3 vs. Kriging Believer")
x_cand = np.linspace(0.0, 1.0, 250)
f_yield_7 = lambda x: np.exp(-2.0 * ((x - 0.628) ** 2)) * np.sin(np.pi * x)

X_start = np.array([0.10, 0.90])
y_start = f_yield_7(X_start)
gp_init7 = kernels_gp.GaussianProcessRegressor(length_scale=0.25, sigma_f=1.0, sigma_n=1e-5, kernel="matern52").fit(X_start, y_start)
mu_i7, std_i7 = gp_init7.predict(x_cand)
ei_i7 = bo_active.expected_improvement(mu_i7, std_i7, y_best=float(np.max(y_start)), xi=0.01)

# 1. Naive Top-3 grid indices of static EI(x):
top3_idx = np.argsort(ei_i7)[-3:][::-1]
naive_batch = x_cand[top3_idx]

# 2. Kriging Believer 3-well hallucination loop:
kb_batch = []
X_virt, y_virt = X_start.copy(), y_start.copy()
for well_k in range(3):
    gp_v = kernels_gp.GaussianProcessRegressor(length_scale=0.25, sigma_f=1.0, sigma_n=1e-5, kernel="matern52").fit(X_virt, y_virt)
    mu_v, std_v = gp_v.predict(x_cand)
    ei_v = bo_active.expected_improvement(mu_v, std_v, y_best=float(np.max(y_virt)), xi=0.01)
    idx_b = int(np.argmax(ei_v))
    xb = float(x_cand[idx_b])
    kb_batch.append(xb)
    X_virt = np.append(X_virt, xb)
    y_virt = np.append(y_virt, float(mu_v[idx_b]))

min_dist_naive = min(abs(naive_batch[i] - naive_batch[j]) for i in range(3) for j in range(i + 1, 3))
min_dist_kb = min(abs(kb_batch[i] - kb_batch[j]) for i in range(3) for j in range(i + 1, 3))
print("Naive Top-3 EI wells      :", np.round(naive_batch, 4), f"| Min pairwise spacing = {min_dist_naive:.4f} (nearly the same point)")
print("Kriging Believer 3 wells  :", np.round(kb_batch, 4), f"| Min pairwise spacing = {min_dist_kb:.4f} (spread out)")
assert min_dist_kb > 0.08 and min_dist_kb > 20.0 * min_dist_naive
''',
        "post2_md": r'''**What Demonstration 2 shows.** The three points with the largest expected improvement are $0.526$, $0.530$ and $0.534$: three parallel runs at practically the same condition. The Kriging-believer rule chooses the first point ($0.530$), adds the predicted mean there to the data as if it had been measured, which removes the uncertainty around it, and repeats; the three points are then $0.530$, $0.301$ and $0.739$, at least $0.21$ apart.

---

## 3. Worked case study

Consider optimizing a catalytic reactor where yield $f_{\mathrm{obj}}(x) = \sin(1.8x) + 0.4x$ increases up to $x \approx 1.0$, but catalyst sintering/exotherm imposes a strict operating ceiling $c_{\mathrm{safety}}(x) = x - 0.60 \le 0.0$ (so the true feasible optimum lies right on the active safety boundary at $x^* = 0.60$, where $f_{\mathrm{obj}}(0.60) = 1.1220$). Let us run a 6-step Constrained BO campaign starting from 3 initial probes $X_0 = \{0.10, 0.50, 0.90\}$ (two safe, one unsafe) and compare it against unconstrained BO.''',
        "demo3_code": r'''heading("Demonstration 3: Constrained BO vs. Unconstrained BO Under a Synthetic Sintering Limit")
f_obj = lambda x: np.sin(1.8 * x) + 0.4 * x
c_safety = lambda x: x - 0.60

X_cbo = np.array([0.10, 0.50, 0.90])
y_cbo = f_obj(X_cbo)
c_cbo = c_safety(X_cbo)

print(f"{'Step':>4s} | {'Proposed x':>10s} | {'Yield f(x)':>10s} | {'Sintering c(x)':>14s} | {'Feasible?':>10s} | {'Best Feasible x*':>16s}")
print("-" * 78)
for step_idx in range(1, 7):
    gp_f = kernels_gp.GaussianProcessRegressor(length_scale=0.30, sigma_f=1.0, sigma_n=1e-5, kernel="matern52").fit(X_cbo, y_cbo)
    gp_c = kernels_gp.GaussianProcessRegressor(length_scale=0.40, sigma_f=1.0, sigma_n=1e-5, kernel="matern52").fit(X_cbo, c_cbo)
    mu_f, std_f = gp_f.predict(x_cand)
    mu_c, std_c = gp_c.predict(x_cand)
    feas_mask = c_cbo <= 1e-4
    feas_best = float(np.max(y_cbo[feas_mask]))
    cei = bo_active.constrained_expected_improvement(mu_f, std_f, feas_best, mu_c, std_c, con_upper=0.0, xi=0.002)
    xn = float(x_cand[int(np.argmax(cei))])
    yn = float(f_obj(np.array([xn]))[0])
    cn = float(c_safety(np.array([xn]))[0])
    X_cbo = np.append(X_cbo, xn)
    y_cbo = np.append(y_cbo, yn)
    c_cbo = np.append(c_cbo, cn)
    feas_mask = c_cbo <= 1e-4
    best_fx = float(X_cbo[feas_mask][int(np.argmax(y_cbo[feas_mask]))])
    print(f"{step_idx:4d} | {xn:10.4f} | {yn:10.5f} | {cn:+14.5f} | {str(cn <= 1e-4):>10s} | {best_fx:16.4f}")

assert abs(best_fx - 0.60) < 0.015
''',
        "post3_md": r'''**What Demonstration 3 shows.** The yield increases with $x$, and the constraint (a synthetic limit standing for sintering of a catalyst) is violated for $x > 0.6$. In six runs the constrained search reaches $x = 0.5984$, just inside the limit. Two of the six runs are infeasible: the first ($x = 0.675$, $c = +0.075$), made when the constraint is hardly known, and the fifth ($x = 1.0$, $c = +0.40$), where the product of a large expected improvement and a small probability of feasibility is still the largest on the grid. The method lowers the chance of an infeasible run; it does not exclude one, and it is not a safety device.

---

## 4. What if: sensitivity to the parameters

What happens as we shift the safety ceiling $c_{\max} \in \{-0.20, -0.10, 0.00, +0.15, +0.35\}$ (corresponding to maximum allowable temperatures $x_{\max} = 0.60 + c_{\max} \in \{0.40, 0.50, 0.60, 0.75, 0.95\}$)? Notice that for $x_{\max} \le 0.85$, the constraint is **active** at the optimum ($x^* = x_{\max}$), whereas for $x_{\max} = 0.95$, the interior unconstrained yield peak near $x^* \approx 0.95$ lies strictly inside the feasible region (**inactive constraint**).''',
        "demo4_code": r'''heading("Demonstration 4: Sweeping the Safety Ceiling c_max from Active to Inactive Regimes")
print(f"{'c_max':>7s} | {'Max Feasible x_max':>18s} | {'cBO Discovered x*':>17s} | {'True Constrained x*':>19s} | {'Constraint Status':>18s}")
print("-" * 88)
for c_lim in [-0.20, -0.10, 0.00, 0.15, 0.35]:
    X_s7 = np.array([0.10, 0.50, 0.90])
    y_s7 = f_obj(X_s7)
    c_s7 = c_safety(X_s7)
    for _ in range(6):
        gf = kernels_gp.GaussianProcessRegressor(length_scale=0.30, sigma_f=1.0, sigma_n=1e-5, kernel="matern52").fit(X_s7, y_s7)
        gc = kernels_gp.GaussianProcessRegressor(length_scale=0.40, sigma_f=1.0, sigma_n=1e-5, kernel="matern52").fit(X_s7, c_s7)
        mf7, sf7 = gf.predict(x_cand)
        mc7, sc7 = gc.predict(x_cand)
        f_mask = c_s7 <= c_lim + 1e-4
        fb = float(np.max(y_s7[f_mask]))
        cei7 = bo_active.constrained_expected_improvement(mf7, sf7, fb, mc7, sc7, con_upper=c_lim, xi=0.002)
        xn7 = float(x_cand[int(np.argmax(cei7))])
        X_s7 = np.append(X_s7, xn7)
        y_s7 = np.append(y_s7, f_obj(np.array([xn7]))[0])
        c_s7 = np.append(c_s7, c_safety(np.array([xn7]))[0])
    f_mask = c_s7 <= c_lim + 1e-4
    x_disc = float(X_s7[f_mask][int(np.argmax(y_s7[f_mask]))])
    feas_grid = x_cand[c_safety(x_cand) <= c_lim + 1e-4]
    x_true_c = float(feas_grid[int(np.argmax(f_obj(feas_grid)))])
    status = "Active Boundary" if c_lim < 0.30 else "Inactive Interior"
    print(f"{c_lim:+7.2f} | {0.60 + c_lim:18.2f} | {x_disc:17.4f} | {x_true_c:19.4f} | {status:>18s}")
    assert abs(x_disc - x_true_c) < 0.025
''',
        "post4_md": r'''**What Demonstration 4 shows.** For the four limits at which the constraint is active, the search ends within $0.002$ of the constrained optimum of the grid. For the loosest limit the optimum is in the interior, at $x = 0.948$, and the search reaches $0.936$.

---

## Inside the algorithm

Below we implement `constrained_expected_improvement` by hand in pure NumPy and verify exact agreement ($< 10^{-12}$) against `engml_3_frontier.bo_active.constrained_expected_improvement`.''',
        "inside_code": r'''heading("Inside the Algorithm: Pure-NumPy Constrained Expected Improvement vs. the Library (bo_active)")
mu_f_a = np.array([0.70, 0.95, 1.15, 1.25])
std_f_a = np.array([0.10, 0.15, 0.20, 0.10])
mu_c_a = np.array([-0.30, -0.05, 0.08, 0.40])
std_c_a = np.array([0.08, 0.10, 0.12, 0.00])
yb_a, cup_a, xi_a = 0.85, 0.0, 0.005

# By hand (pure NumPy):
ei_base = bo_active.expected_improvement(mu_f_a, std_f_a, y_best=yb_a, xi=xi_a)
safe_sc = np.where(std_c_a < 1e-12, 1.0, std_c_a)
z_feas = (cup_a - mu_c_a) / safe_sc
cdf_feas = 0.5 * (1.0 + np.vectorize(math.erf)(z_feas / np.sqrt(2.0)))
p_feas_hand = np.where(std_c_a < 1e-12, np.where(mu_c_a <= cup_a, 1.0, 0.0), cdf_feas)
cei_hand = ei_base * p_feas_hand

# Library:
cei_lib = bo_active.constrained_expected_improvement(mu_f_a, std_f_a, yb_a, mu_c_a, std_c_a, con_upper=cup_a, xi=xi_a)

print("by hand (pure NumPy) cEI:", np.round(cei_hand, 8))
print("library               cEI:", np.round(cei_lib, 8))
diff_cei = float(np.max(np.abs(cei_hand - cei_lib)))
print(f"Max |cei_hand - cei_lib| = {diff_cei:.3e}")
assert diff_cei < 1e-12
''',
        "ex1_prompt": r'''Use the Kriging believer hallucination strategy to select a batch of $B = 3$ parallel experiments on `x_cand` starting from $X_0 = \{0.10, 0.90\}$ for `f_yield_7`, and verify that all 3 proposed batch points are mutually separated by at least $\Delta x > 0.08$.''',
        "ex2_prompt": r'''Audit what happens if an engineer runs **unconstrained expected improvement** (`expected_improvement`) on the sintering-constrained reactor problem (`f_obj`, `c_safety <= 0`) starting from $X_0 = \{0.10, 0.50, 0.90\}$ for 6 steps: verify that unconstrained EI dispatches $\ge 5$ of 6 runs into the forbidden sintering zone ($x > 0.60$) and converges to an unsafe optimum $x_{\mathrm{uncon}}^* > 0.85$.''',
        "ex3_prompt": r'''Implement a constant liar / pessimistic believer batch selector `select_batch_constant_liar(X_init, y_init, x_grid, batch_size=4, strategy='min')` that hallucinates $y_{\mathrm{lie}} = \min(\mathbf{y})$ (`strategy='min'`, pessimistic liar) or $y_{\mathrm{lie}} = \mu_*(x_b)$ (`strategy='mean'`, Kriging believer) to design a 4-well plate. Verify that both strategies produce 4 wells with minimum pairwise spacing $> 0.08$.''',
        "ex1_code": r'''dists = [abs(kb_batch[i] - kb_batch[j]) for i in range(3) for j in range(i + 1, 3)]
print("Kriging Believer 3-well batch points:", np.round(kb_batch, 4), "| Min pairwise distance:", f"{min(dists):.4f}")
assert min(dists) > 0.08
''',
        "ex2_code": r'''X_unc = np.array([0.10, 0.50, 0.90])
y_unc = f_obj(X_unc)
unsafe_proposals = []
for _ in range(6):
    gp_un = kernels_gp.GaussianProcessRegressor(length_scale=0.30, sigma_f=1.0, sigma_n=1e-5, kernel="matern52").fit(X_unc, y_unc)
    mu_un, std_un = gp_un.predict(x_cand)
    ei_un = bo_active.expected_improvement(mu_un, std_un, y_best=float(np.max(y_unc)), xi=0.002)
    xn_un = float(x_cand[int(np.argmax(ei_un))])
    unsafe_proposals.append(xn_un)
    X_unc = np.append(X_unc, xn_un)
    y_unc = np.append(y_unc, f_obj(np.array([xn_un]))[0])

n_unsafe = sum(xp > 0.60 for xp in unsafe_proposals)
x_opt_unc = float(X_unc[int(np.argmax(y_unc))])
print("Unconstrained EI 6 proposed temperatures:", np.round(unsafe_proposals, 4), f"| Unsafe runs = {n_unsafe}/6 | Final x* = {x_opt_unc:.4f}")
assert n_unsafe >= 5 and x_opt_unc > 0.85
''',
        "ex3_code": r'''def select_batch_constant_liar(
    X_init: np.ndarray, y_init: np.ndarray, x_grid: np.ndarray, batch_size: int = 4, strategy: str = "min"
) -> np.ndarray:
    Xv = np.asarray(X_init, dtype=float).copy()
    yv = np.asarray(y_init, dtype=float).copy()
    chosen = []
    for _ in range(batch_size):
        gp_l = kernels_gp.GaussianProcessRegressor(length_scale=0.22, sigma_f=1.0, sigma_n=1e-5, kernel="matern52").fit(Xv, yv)
        mu_l, std_l = gp_l.predict(x_grid)
        ei_l = bo_active.expected_improvement(mu_l, std_l, y_best=float(np.max(yv)), xi=0.01)
        idx_l = int(np.argmax(ei_l))
        x_sel = float(x_grid[idx_l])
        chosen.append(x_sel)
        y_lie = float(np.min(y_init)) if strategy == "min" else float(mu_l[idx_l])
        Xv = np.append(Xv, x_sel)
        yv = np.append(yv, y_lie)
    return np.asarray(chosen)

b_min = select_batch_constant_liar(X_start, y_start, x_cand, batch_size=4, strategy="min")
b_mean = select_batch_constant_liar(X_start, y_start, x_cand, batch_size=4, strategy="mean")
d_min = min(abs(b_min[i] - b_min[j]) for i in range(4) for j in range(i + 1, 4))
d_mean = min(abs(b_mean[i] - b_mean[j]) for i in range(4) for j in range(i + 1, 4))
print("Constant Liar (min) 4-well plate :", np.round(b_min, 4), f"| Min spacing = {d_min:.4f}")
print("Kriging Believer    4-well plate :", np.round(b_mean, 4), f"| Min spacing = {d_mean:.4f}")
assert d_min > 0.08 and d_mean > 0.08
''',
        "ex1_exp": r'''Adding the predicted mean at the first point to the data as if it had been measured removes the uncertainty there, so the expected improvement at and near that point falls to zero, and the second and third points are chosen elsewhere: $0.530$, then $0.301$ and $0.739$, at least $0.21$ apart.''',
        "ex2_exp": r'''Without the constraint, the expected improvement follows the yield, which increases with $x$. Five of the six proposed runs ($0.747$, $1.0$, $0.960$, $0.635$, $0.835$) are above the limit $x = 0.6$, and the search ends at $x = 1$, the most infeasible point of the domain.''',
        "ex3_takeaway": r'''**Discussion.** The pessimistic constant liar (`strategy='min'`, Ginsbourger et al. 2010) suppresses both $\sigma_*(x_b)$ and the local posterior mean $\mu_*(x)$ around $x_b$ without raising $y_{\mathrm{best}}$, which also spreads the batch. Here the two rules give nearly the same four points; the smallest spacing is $0.193$ for the constant liar and $0.201$ for the Kriging believer.''',
    },
    {
        "num": r'''08''',
        "slug": r'''08_differentiable_tanh_mlps_and_exact_spatial_autodiff''',
        "title": r'''8. A differentiable network and its exact derivatives''',
        "hook": r'''To impose a differential equation on a neural network, the derivatives of the network with respect to its input are needed, not only with respect to its weights. For a network with one hidden layer of $\tanh$ units they have closed forms. The lecture derives the first three, checks them against finite differences, and shows why a network with piecewise-linear units cannot represent a second-order equation.''',
        "objectives": [
            r'''Write a network with one hidden layer of $\tanh$ units (`neural_mlp.DifferentiableMLP1D`).''',
            r'''Derive its first three derivatives with respect to the input.''',
            r'''Check the derivatives against central finite differences.''',
            r'''Show that a network with ReLU units has a zero second derivative, and how the scale of the input weights amplifies higher derivatives.''',
        ],
        "theory_md": r'''## 1. Principles and governing equations

Consider a scalar field $u_\theta(x)$ (such as dimensionless reactant concentration $C(x)/C_s$ or temperature $\theta(x)$ across a catalyst pellet $x \in [-1, 1]$) represented by a $1$-hidden-layer multilayer perceptron (MLP) with $H$ hidden neurons, input weights $\mathbf{w} \in \mathbb{R}^H$, biases $\mathbf{b} \in \mathbb{R}^H$, output weights $\mathbf{v} \in \mathbb{R}^H$, scalar bias $c \in \mathbb{R}$, and smooth activation $\sigma(z) = \tanh(z)$:

$$
u_\theta(x) = \sum_{j=1}^H v_j\,\tanh(z_j(x)) + c, \qquad z_j(x) = w_j x + b_j \tag{1.1}
$$

Using the fundamental hyperbolic identity $\frac{\mathrm{d}}{\mathrm{d}z}\tanh(z) = \mathrm{sech}^2(z) = 1 - \tanh^2(z)$ and applying the chain rule $\frac{\mathrm{d}z_j}{\mathrm{d}x} = w_j$ repeatedly yields exact analytical formulas for the first three spatial derivatives:

$$
\frac{\mathrm{d}u_\theta}{\mathrm{d}x} = \sum_{j=1}^H v_j w_j\,\mathrm{sech}^2(z_j) = \sum_{j=1}^H v_j w_j\left(1 - \tanh^2(z_j)\right) \tag{1.2}
$$

$$
\frac{\mathrm{d}^2 u_\theta}{\mathrm{d}x^2} = \sum_{j=1}^H -2 v_j w_j^2 \tanh(z_j)\,\mathrm{sech}^2(z_j) \tag{1.3}
$$

$$
\frac{\mathrm{d}^3 u_\theta}{\mathrm{d}x^3} = \sum_{j=1}^H -2 v_j w_j^3\,\mathrm{sech}^2(z_j)\left(1 - 3\tanh^2(z_j)\right) \tag{1.4}
$$

By contrast, consider the rectified linear activation $\mathrm{ReLU}(z) = \max(0, z)$:

$$
\mathrm{ReLU}'(z) = H(z) = \begin{cases} 1 & z > 0 \\ 0 & z < 0 \end{cases}, \qquad
\mathrm{ReLU}''(z) = \delta(z) = 0 \quad \forall\, z \ne 0 \tag{1.5}
$$

Consequently, for any input $x$ not landing on the measure-zero set of kink points $\{-b_j/w_j\}_{j=1}^H$, a ReLU network has $u_{\mathrm{ReLU}}''(x) \equiv 0$ and predicts **zero diffusive flux divergence** $D\,\mathrm{d}^2 u/\mathrm{d}x^2 \equiv 0$ everywhere.''',
        "demo1_code": r'''heading("Demonstration 1: Single-Neuron Hyperbolic Derivatives sigma, sigma', sigma'', sigma^(3)")
z_grid = np.array([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0])
th = np.tanh(z_grid)
s2 = 1.0 - (th ** 2)
d1 = s2
d2 = -2.0 * th * s2
d3 = -2.0 * s2 * (1.0 - 3.0 * (th ** 2))

print("     z |    tanh(z) |  sigma'(z)=sech^2 |   sigma''(z) |  sigma^(3)(z)")
print("-" * 68)
for zv, t0, s_1, s_2, s_3 in zip(z_grid, th, d1, d2, d3):
    print(f"{zv:6.2f} | {t0:+10.6f} | {s_1:+17.6f} | {s_2:+12.6f} | {s_3:+13.6f}")

# Check roots of sigma''(z) = 0 (at z = 0) and sigma^(3)(z) = 0 (at tanh^2(z) = 1/3):
z_infl = float(np.arctanh(1.0 / np.sqrt(3.0)))
th_i = np.tanh(z_infl)
d3_infl = -2.0 * (1.0 - th_i ** 2) * (1.0 - 3.0 * (th_i ** 2))
assert abs(d2[3]) == 0.0 and abs(d3_infl) < 1e-15
''',
        "post1_md": r'''**What Demonstration 1 shows.** The derivatives of $\tanh z$ alternate in parity: $\tanh z$ is odd, its first derivative $\mathrm{sech}^2 z$ is even with a maximum of $1$ at $z = 0$, the second derivative is odd, and the third is even with the value $-2$ at $z = 0$. All of them are polynomials in $\tanh z$, so one evaluation of $\tanh$ gives the function and its first three derivatives.

---

## 2. Numerical walkthrough

Let us now evaluate a 16-neuron `DifferentiableMLP1D(n_hidden=16, seed=2026)` across 25 spatial points $x \in [-1.8, 1.8]$ and verify its exact analytical derivatives $u'(x)$, $u''(x)$, and $u^{(3)}(x)$ against central finite-difference stencils with step size $\varepsilon = 10^{-4}$.''',
        "demo2_code": r'''heading("Demonstration 2: Analytical Spatial Autodiff vs. Central Finite-Difference Stencils")
mlp_8 = neural_mlp.DifferentiableMLP1D(n_hidden=16, seed=2026)
x_test_8 = np.linspace(-1.8, 1.8, 25)
eps_8 = 1e-4

out0 = mlp_8.forward_and_derivatives(x_test_8)
out_p = mlp_8.forward_and_derivatives(x_test_8 + eps_8)
out_m = mlp_8.forward_and_derivatives(x_test_8 - eps_8)

du_fd = (out_p["u"] - out_m["u"]) / (2.0 * eps_8)
d2u_fd = (out_p["u"] - 2.0 * out0["u"] + out_m["u"]) / (eps_8 ** 2)
d3u_fd = (out_p["d2u_dx2"] - out_m["d2u_dx2"]) / (2.0 * eps_8)

err1 = float(np.max(np.abs(out0["du_dx"] - du_fd)))
err2 = float(np.max(np.abs(out0["d2u_dx2"] - d2u_fd)))
err3 = float(np.max(np.abs(out0["d3u_dx3"] - d3u_fd)))

print("     x |     u_exact |    u'_exact |   u''_exact |  |u''_exact - u''_FD|")
print("-" * 70)
for idx_s in [0, 6, 12, 18, 24]:
    print(f"{x_test_8[idx_s]:6.2f} | {out0['u'][idx_s]:+11.6f} | {out0['du_dx'][idx_s]:+11.6f} | {out0['d2u_dx2'][idx_s]:+11.6f} | {abs(out0['d2u_dx2'][idx_s] - d2u_fd[idx_s]):21.3e}")

print(f"\nMax analytical vs FD error: |u^(1)| = {err1:.3e} | |u^(2)| = {err2:.3e} | |u^(3)| = {err3:.3e}")
assert err1 < 1e-7 and err2 < 1e-6 and err3 < 1e-6
''',
        "post2_md": r'''**What Demonstration 2 shows.** The derivatives of the network with respect to its input, computed from the formulas, agree with central finite differences to $1\times 10^{-8}$ (first), $4\times 10^{-8}$ (second) and $3\times 10^{-7}$ (third). These differences are the errors of the finite differences, as Lecture 9 shows.

---

## 3. Worked case study

Suppose we substitute a neural network trial function $u_\theta(x)$ into the 1-D reaction–diffusion operator $\mathcal{R}[u] (x) = D\,\frac{\mathrm{d}^2 u}{\mathrm{d}x^2} - k_1 u(x)$. Let us compare our smooth $\tanh$ MLP against a piecewise-linear ReLU MLP $u_{\mathrm{ReLU}}(x) = \sum_{j=1}^H v_j \max(0, w_j x + b_j)$ when evaluating the diffusive Laplacian term $\frac{\mathrm{d}^2 u}{\mathrm{d}x^2}$ across `x_test_8`.''',
        "demo3_code": r'''heading("Demonstration 3: Diffusive Flux Divergence d^2u/dx^2 — Smooth Tanh MLP vs. ReLU MLP Failure")
def relu_forward(x: np.ndarray, w: np.ndarray, b: np.ndarray, v: np.ndarray) -> np.ndarray:
    Z = x[:, None] * w[None, :] + b[None, :]
    return np.maximum(0.0, Z) @ v

# Choose biases so no kink -b_j / w_j falls within h_fd of x_test_8:
w_r = np.ones(8)
b_r = np.array([-3.5, -2.5, 2.5, 3.5, 4.5, 5.5, -4.5, -5.5])
v_r = np.linspace(0.5, 2.0, 8)
h_fd = 1e-2

u_relu = relu_forward(x_test_8, w_r, b_r, v_r)
du_relu = (relu_forward(x_test_8 + h_fd, w_r, b_r, v_r) - relu_forward(x_test_8 - h_fd, w_r, b_r, v_r)) / (2.0 * h_fd)
d2_relu = (relu_forward(x_test_8 + h_fd, w_r, b_r, v_r) - 2.0 * u_relu + relu_forward(x_test_8 - h_fd, w_r, b_r, v_r)) / (h_fd ** 2)

print(f"ReLU MLP: ||u(x)||_2 = {np.linalg.norm(u_relu):8.4f} | ||u'(x)||_2 = {np.linalg.norm(du_relu):8.4f} | max |u''(x)| = {np.max(np.abs(d2_relu)):.2e} (Identically zero)")
print(f"Tanh MLP: ||u(x)||_2 = {np.linalg.norm(out0['u']):8.4f} | ||u'(x)||_2 = {np.linalg.norm(out0['du_dx']):8.4f} | ||u''(x)||_2 = {np.linalg.norm(out0['d2u_dx2']):8.4f}")
assert np.max(np.abs(d2_relu)) < 1e-6 and np.linalg.norm(out0["d2u_dx2"]) > 1.0
''',
        "post3_md": r'''**What Demonstration 3 shows.** A network with ReLU activations is piecewise linear in its input. Its values and slopes are not zero ($\|u\|_2 = 108.8$, $\|u'\|_2 = 25.0$), and its second derivative is zero everywhere except at the kinks ($10^{-10}$ here). In the residual of a second-order equation such as $D u'' - k u = 0$, the diffusion term would be absent. The network with $\tanh$ activations has a second derivative ($\|u''\|_2 = 3.67$), which is why smooth activations are used when a differential equation is imposed on the network.

---

## 4. What if: sensitivity to the parameters

How does the input weight scale $\sigma_w$ (where $w_j \sim \mathcal{N}(0, \sigma_w^2)$) control the spatial frequency spectrum and higher-derivative norms $\|u_\theta^{(m)}\|_2$ of a $\tanh$ MLP? Notice from Eqs. (1.2)–(1.4) that the $m$-th spatial derivative carries a factor of $w_j^m$:

$$
\left\|\frac{\mathrm{d}^m u_\theta}{\mathrm{d}x^m}\right\|_2 \propto \sigma_w^m \tag{1.6}
$$

Let us sweep $\sigma_w \in \{0.25, 0.50, 1.00, 2.00, 3.50\}$ and measure how rapidly the 1st, 2nd, and 3rd derivative norms grow.''',
        "demo4_code": r'''heading("Demonstration 4: Input Weight Scale sigma_w Sweep — Higher-Derivative Amplification w_j^m")
base_mlp = neural_mlp.DifferentiableMLP1D(n_hidden=16, seed=2026)
w_unit = base_mlp.w.copy()

print(f"{'Weight Scale s_w':>16s} | {'||u||_2':>10s} | {'||du/dx||_2':>12s} | {'||d2u/dx2||_2':>14s} | {'||d3u/dx3||_2':>14s}")
print("-" * 76)
d3_norms = []
for sw in [0.25, 0.50, 1.00, 2.00, 3.50]:
    base_mlp.w = sw * w_unit
    o_sw = base_mlp.forward_and_derivatives(x_test_8)
    n0 = float(np.linalg.norm(o_sw["u"]))
    n1 = float(np.linalg.norm(o_sw["du_dx"]))
    n2 = float(np.linalg.norm(o_sw["d2u_dx2"]))
    n3 = float(np.linalg.norm(o_sw["d3u_dx3"]))
    d3_norms.append(n3)
    print(f"{sw:16.2f} | {n0:10.4f} | {n1:12.4f} | {n2:14.4f} | {n3:14.4f}")

base_mlp.w = w_unit
assert d3_norms[-1] > 100.0 * d3_norms[0], "Third derivative norm scales strongly with input frequency w_j^3."
''',
        "post4_md": r'''**What Demonstration 4 shows.** When the scale of the input weights is raised from $0.25$ to $3.5$, a factor of $14$, the norm of the network itself hardly changes ($4.9$ to $4.3$), while the norm of the third derivative grows from $0.35$ to $222$, a factor of $630$: the $m$-th derivative carries the factor $w_j^m$. Residuals of differential equations are therefore sensitive to the scale of the first layer.

---

## Inside the algorithm

Below we implement `DifferentiableMLP1D.forward_and_derivatives` by hand in pure NumPy and verify exact agreement ($< 10^{-12}$) across `u`, `du_dx`, `d2u_dx2`, and `d3u_dx3`.''',
        "inside_code": r'''heading("Inside the Algorithm: Pure-NumPy Analytical Spatial Autodiff vs. the Library (neural_mlp)")
xv_8 = x_test_8
Z_hand_8 = xv_8[:, None] * mlp_8.w[None, :] + mlp_8.b[None, :]
th_8 = np.tanh(Z_hand_8)
sech2_8 = 1.0 - (th_8 ** 2)
d_sech2_8 = -2.0 * th_8 * sech2_8
d2_sech2_8 = -2.0 * sech2_8 * (1.0 - 3.0 * (th_8 ** 2))

u_hand_8 = th_8 @ mlp_8.v + mlp_8.c
du_hand_8 = (sech2_8 * mlp_8.w[None, :]) @ mlp_8.v
d2u_hand_8 = (d_sech2_8 * (mlp_8.w[None, :] ** 2)) @ mlp_8.v
d3u_hand_8 = (d2_sech2_8 * (mlp_8.w[None, :] ** 3)) @ mlp_8.v

out_lib_8 = mlp_8.forward_and_derivatives(xv_8)
e_u = float(np.max(np.abs(u_hand_8 - out_lib_8["u"])))
e_du = float(np.max(np.abs(du_hand_8 - out_lib_8["du_dx"])))
e_d2 = float(np.max(np.abs(d2u_hand_8 - out_lib_8["d2u_dx2"])))
e_d3 = float(np.max(np.abs(d3u_hand_8 - out_lib_8["d3u_dx3"])))

print("by hand (pure NumPy) d2u_dx2[:4]:", np.round(d2u_hand_8[:4], 8))
print("library               d2u_dx2[:4]:", np.round(out_lib_8["d2u_dx2"][:4], 8))
print(f"Max diffs: u={e_u:.2e} | u'={e_du:.2e} | u''={e_d2:.2e} | u^(3)={e_d3:.2e}")
assert max(e_u, e_du, e_d2, e_d3) < 1e-12
''',
        "ex1_prompt": r'''Construct the 8-unit piecewise-linear ReLU network on `x_test_8` with non-overlapping kink thresholds and verify that its central-difference second derivative vanishes to numerical roundoff (`max |d2u_relu| < 1e-6`), whereas the smooth $\tanh$ network `mlp_8` has non-zero curvature norm $\|u_\theta''\|_2 > 1.0$.''',
        "ex2_prompt": r'''Audit **hyperbolic saturation vanishing curvature**: evaluate `mlp_8.forward_and_derivatives` in the far-field saturation zone $x_{\mathrm{far}} = \{1.0, 50.0, 200.0, 600.0\}$ where $|w_j x + b_j| \gg 1$, and verify that because $\mathrm{sech}^2(z) \approx 4e^{-2|z|} \to 0$, all spatial derivatives $u', u'', u^{(3)}$ decay exponentially toward zero ($< 10^{-6}$ at $x = 600$). Explain why input normalization `StandardScaler` is mandatory before training a $\tanh$ PINN.''',
        "ex3_prompt": r'''Derive and implement a function `mlp_fourth_derivative(mlp, x)` that computes the exact analytical **4th spatial derivative** $\frac{\mathrm{d}^4 u_\theta}{\mathrm{d}x^4} = \sum_{j=1}^H 8 v_j w_j^4 \tanh(z_j)\,\mathrm{sech}^2(z_j)\left(3\,\mathrm{sech}^2(z_j) - 1\right)$ (needed for 4th-order Cahn–Hilliard spinodal phase-field and Euler–Bernoulli beam PDEs.). Verify `mlp_fourth_derivative` against the central finite difference of `d3u_dx3` ($\varepsilon = 10^{-4}$) on `x_test_8` to within $10^{-5}$.''',
        "ex1_code": r'''print(f"ReLU MLP max |u''(x)| = {np.max(np.abs(d2_relu)):.2e} | Tanh MLP ||u''(x)||_2 = {np.linalg.norm(out0['d2u_dx2']):.4f}")
assert np.max(np.abs(d2_relu)) < 1e-6 and np.linalg.norm(out0["d2u_dx2"]) > 1.0
''',
        "ex2_code": r'''x_far = np.array([1.0, 50.0, 200.0, 600.0])
out_far = mlp_8.forward_and_derivatives(x_far)
for xf, d1f, d2f, d3f in zip(x_far, out_far["du_dx"], out_far["d2u_dx2"], out_far["d3u_dx3"]):
    print(f"x = {xf:5.1f} | du/dx = {d1f:+.3e} | d2u/dx2 = {d2f:+.3e} | d3u/dx3 = {d3f:+.3e}")
assert abs(out_far["du_dx"][-1]) < 1e-6 and abs(out_far["d2u_dx2"][-1]) < 1e-6
''',
        "ex3_code": r'''def mlp_fourth_derivative(mlp: neural_mlp.DifferentiableMLP1D, x: np.ndarray) -> np.ndarray:
    xv = np.asarray(x, dtype=float).ravel()
    Z = xv[:, None] * mlp.w[None, :] + mlp.b[None, :]
    th = np.tanh(Z)
    s2 = 1.0 - (th ** 2)
    # d/dz [4*s2 - 6*s2^2] = (4 - 12*s2) * (-2*th*s2) = 8*th*s2*(3*s2 - 1)
    d3_sech2 = 8.0 * th * s2 * (3.0 * s2 - 1.0)
    return (d3_sech2 * (mlp.w[None, :] ** 4)) @ mlp.v

d4_exact = mlp_fourth_derivative(mlp_8, x_test_8)
d4_fd = (out_p["d3u_dx3"] - out_m["d3u_dx3"]) / (2.0 * eps_8)
err4 = float(np.max(np.abs(d4_exact - d4_fd)))
print(f"4th spatial derivative d^4u/dx^4 (Cahn-Hilliard operator) max error vs FD: {err4:.3e}")
assert err4 < 1e-5
''',
        "ex1_exp": r'''Between any two adjacent kink thresholds $-b_j/w_j$, a ReLU network is an affine function $u_{\mathrm{ReLU}}(x) = a_{\mathrm{loc}} x + c_{\mathrm{loc}}$, so its second derivative is identically zero. By contrast, $\tanh(z)$ is smooth ($C^\infty$) and provides non-vanishing curvature across the domain.''',
        "ex2_exp": r'''If an engineer feeds unscaled physical coordinates (such as temperature $T = 500\;\mathrm{K}$ or pressure $P = 10^5\;\mathrm{Pa}$) directly into a $\tanh(w_j x + b_j)$ layer with $w_j \sim \mathcal{O}(1)$, every hidden neuron saturates at $\tanh(z_j) = \pm 1.0$ where $\mathrm{sech}^2(z_j) = 0$. Nondimensionalizing spatial coordinates to $[-1, 1]$ or $[0, 1]$ keeps $z_j$ inside the active non-saturated zone.''',
        "ex3_takeaway": r'''**Discussion.** Writing $\frac{\mathrm{d}^3}{\mathrm{d}z^3}\tanh(z) = -2\,\mathrm{sech}^2(z)(3\,\mathrm{sech}^2(z) - 2) = 4 s_2 - 6 s_2^2$ and differentiating with $\frac{\mathrm{d}s_2}{\mathrm{d}z} = -2\tanh(z)\,s_2$ yields $(4 - 12 s_2)(-2\tanh(z)\,s_2) = 8\tanh(z)\,\mathrm{sech}^2(z)(3\,\mathrm{sech}^2(z) - 1)$, enabling exact meshless evaluation of fourth-order Cahn–Hilliard spinodal decomposition operators.''',
    },
    {
        "num": r'''09''',
        "slug": r'''09_numerical_differentiation_tradeoffs_and_elms''',
        "title": r'''9. Finite differences, rounding error and networks with a fixed hidden layer''',
        "hook": r'''A finite difference has two errors with opposite dependence on the step: the truncation error grows with the step and the rounding error grows as the step shrinks. The lecture measures both and finds the optimal steps for first and second derivatives. It then fits a network whose hidden layer is fixed at random values, so that only a linear least-squares problem remains, and examines how accurately the derivatives of the fit reproduce those of the function.''',
        "objectives": [
            r'''Derive the truncation and rounding errors of central differences for the first and second derivative.''',
            r'''Measure the optimal step for each and compare it with $\varepsilon_{\mathrm{mach}}^{1/3}$ and $\varepsilon_{\mathrm{mach}}^{1/4}$.''',
            r'''Fit a network with a fixed random hidden layer by linear least squares (`fit_elm`).''',
            r'''Measure how accurately the fit reproduces the first and second derivatives of the function, and how this depends on the number of hidden units and on regularization.''',
        ],
        "theory_md": r'''## 1. Principles and governing equations

### 1.1 The Finite-Difference Truncation vs. Roundoff V-Curve
In IEEE-754 64-bit floating-point arithmetic, every function evaluation $\tilde{u}(x) = u(x)(1 + \delta)$ carries a relative roundoff error $|\delta| \le \varepsilon_{\mathrm{mach}} = 2^{-52} \approx 2.22 \times 10^{-16}$. When we approximate the **first derivative** by the 2-point central stencil and the **second derivative** by the 3-point central stencil:

$$
D_1(h) = \frac{\tilde{u}(x+h) - \tilde{u}(x-h)}{2h}, \qquad
D_2(h) = \frac{\tilde{u}(x+h) - 2\tilde{u}(x) + \tilde{u}(x-h)}{h^2} \tag{1.1}
$$

Taylor expansion combined with worst-case roundoff propagation bounds the total absolute errors $E_1(h) = |D_1(h) - u'(x)|$ and $E_2(h) = |D_2(h) - u''(x)|$:

$$
E_1(h) \le \underbrace{\frac{h^2}{6}|u^{(3)}(x)|}_{\text{Taylor truncation}} + \underbrace{\frac{\varepsilon_{\mathrm{mach}}|u(x)|}{h}}_{\text{catastrophic cancellation}} \quad \Longrightarrow \quad h_{\mathrm{opt}}^{(1)} \propto \varepsilon_{\mathrm{mach}}^{1/3} \approx 6 \times 10^{-6}, \quad E_1(h_{\mathrm{opt}}^{(1)}) \propto \varepsilon_{\mathrm{mach}}^{2/3} \approx 10^{-11} \tag{1.2}
$$

$$
E_2(h) \le \underbrace{\frac{h^2}{12}|u^{(4)}(x)|}_{\text{Taylor truncation}} + \underbrace{\frac{4\varepsilon_{\mathrm{mach}}|u(x)|}{h^2}}_{\text{catastrophic cancellation}} \quad \Longrightarrow \quad h_{\mathrm{opt}}^{(2)} \propto \varepsilon_{\mathrm{mach}}^{1/4} \approx 1.2 \times 10^{-4}, \quad E_2(h_{\mathrm{opt}}^{(2)}) \propto \varepsilon_{\mathrm{mach}}^{1/2} \approx 10^{-8} \tag{1.3}
$$

Eq. (1.3) has a practical consequence: for a second derivative, reducing $h$ from $10^{-4}$ to $10^{-8}$ does **not** improve the accuracy; it removes all 16 digits of double precision, because $h^2 = 10^{-16} \approx \varepsilon_{\mathrm{mach}}$. Analytical neural differentiation evaluates $u_\theta''(x)$ directly from Eq. (1.3) of Lecture 8 with **zero step size $h$**.

### 1.2 Extreme learning machines (Huang et al., 2006)
Training all layers $(\mathbf{w}, \mathbf{b}, \mathbf{v}, c)$ of an MLP by non-convex gradient descent requires thousands of epochs. In an **extreme learning machine (ELM)**, we draw the hidden weights $(\mathbf{w}, \mathbf{b})$ from a fixed random distribution and solve a strictly convex ridge regression for the output layer $\boldsymbol{\theta}_{\mathrm{out}} = [\mathbf{v}^\top, c]^\top \in \mathbb{R}^{H+1}$:

$$
\boldsymbol{\Phi} = \begin{pmatrix} \tanh(\mathbf{x}\mathbf{w}^\top + \mathbf{1}\mathbf{b}^\top) & \mathbf{1} \end{pmatrix} \in \mathbb{R}^{N\times(H+1)}, \qquad
\left(\boldsymbol{\Phi}^\top\boldsymbol{\Phi} + \lambda\mathbf{I}_{\mathrm{reg}}\right)\boldsymbol{\theta}_{\mathrm{out}} = \boldsymbol{\Phi}^\top\mathbf{y} \tag{1.4}
$$''',
        "demo1_code": r'''heading("Demonstration 1: The V-Shaped Truncation vs. Roundoff Curve Across 9 Decades of Step Size h")
mlp_9 = neural_mlp.DifferentiableMLP1D(n_hidden=16, seed=11)
x0_9 = np.array([0.35])
exact_0 = mlp_9.forward_and_derivatives(x0_9)
u0_val = float(exact_0["u"][0])
d1_exact = float(exact_0["du_dx"][0])
d2_exact = float(exact_0["d2u_dx2"][0])

h_decades = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
print("Step Size h | 1st Deriv Error E_1(h) | 2nd Deriv Error E_2(h) |  Dominant Error Regime (for u'')")
print("-" * 96)
errs_d1, errs_d2 = {}, {}
for hv in h_decades:
    up = float(mlp_9.forward_and_derivatives(x0_9 + hv)["u"][0])
    um = float(mlp_9.forward_and_derivatives(x0_9 - hv)["u"][0])
    e1 = abs((up - um) / (2.0 * hv) - d1_exact)
    e2 = abs((up - 2.0 * u0_val + um) / (hv ** 2) - d2_exact)
    errs_d1[hv], errs_d2[hv] = e1, e2
    regime = "Optimal Balance (h ~ eps^(1/4))" if hv == 1e-4 else ("Taylor Truncation O(h^2)" if hv > 1e-4 else "IEEE-754 Roundoff O(eps/h^2)")
    print(f"{hv:11.1e} | {e1:22.3e} | {e2:22.3e} | {regime:>32s}")

assert errs_d2[1e-4] < 1e-7
assert errs_d2[1e-1] > 1e3 * errs_d2[1e-4]
assert errs_d2[1e-7] > 1e3 * errs_d2[1e-4]
''',
        "post1_md": r'''**What Demonstration 1 shows.** The error of the central difference for the second derivative falls by a factor of $100$ for each decade of $h$ from $10^{-1}$ to $10^{-3}$, which is the truncation error of order $h^2$. It is smallest at $h = 10^{-4}$ ($1.2\times 10^{-8}$) and then grows by about a factor of $100$ per decade, reaching $0.44$ at $h = 10^{-8}$: the rounding error of the difference is divided by $h^2$. The optimum is near $\varepsilon_{\mathrm{mach}}^{1/4} \approx 10^{-4}$. For the first derivative the rounding error is divided by $h$ only, and the minimum ($3\times 10^{-11}$) is near $h = 10^{-6}$.

---

## 2. Numerical walkthrough

Now let us inspect the random feature design matrix $\boldsymbol{\Phi} \in \mathbb{R}^{N\times(H+1)}$ of an extreme learning machine (`fit_elm`) and trace how solving the $(H+1)\times(H+1)$ normal equations aligns the smooth $\tanh$ basis functions with a target reaction profile $y(x) = \sin(\pi x) + 0.5x^2$ on $x \in [-1, 1]$.''',
        "demo2_code": r'''heading("Demonstration 2: Step-by-Step ELM Feature Matrix Assembly & Convex Normal Equations")
x_elm = np.linspace(-1.0, 1.0, 60)
y_target = np.sin(np.pi * x_elm) + 0.5 * (x_elm ** 2)
dy_target = np.pi * np.cos(np.pi * x_elm) + x_elm
d2y_target = -(np.pi ** 2) * np.sin(np.pi * x_elm) + 1.0

net_24 = neural_mlp.DifferentiableMLP1D(n_hidden=24, seed=11).fit_elm(x_elm, y_target, lam=1e-10)
chk_24 = net_24.forward_and_derivatives(x_elm)

err_u = float(np.max(np.abs(chk_24["u"] - y_target)))
err_du = float(np.max(np.abs(chk_24["du_dx"] - dy_target)))
err_d2u = float(np.max(np.abs(chk_24["d2u_dx2"] - d2y_target)))

print(f"ELM (H=24) fitted output weight norm ||v||_2 = {np.linalg.norm(net_24.v):.4f} | intercept c = {net_24.c:+.6f}")
print(f"Max approximation error on u(x)   : {err_u:.3e}")
print(f"Max approximation error on u'(x)  : {err_du:.3e}")
print(f"Max approximation error on u''(x) : {err_d2u:.3e}")
assert err_u < 5e-4 and err_du < 1e-2 and err_d2u < 0.25
''',
        "post2_md": r'''**What Demonstration 2 shows.** The network has $24$ hidden units with fixed random weights; only the output weights are fitted, by linear least squares, to $60$ values of the function. No derivative is used in the fit. The fitted network reproduces the function to $1.6\times 10^{-4}$, its first derivative to $7.5\times 10^{-3}$ and its second derivative to $0.20$ (the second derivative itself is of order $\pi^2 \approx 10$). Each differentiation costs between one and two digits of accuracy.

---

## 3. Worked case study

The network of Demonstration 2 is fitted to $45$ values of the same test function, $y = \sin\pi x + 0.5x^2$. Its second derivative from the closed formula is compared with a central difference of the same network with a step of $0.25$, which is far larger than the optimum found in Demonstration 1.''',
        "demo3_code": r'''heading("Demonstration 3: Second Derivative of a Fitted Network — Analytical vs. a Coarse Finite-Difference Step")
x_arr = np.linspace(-0.9, 0.9, 45)
y_arr = np.sin(np.pi * x_arr) + 0.5 * (x_arr ** 2)
d2y_arr_true = -(np.pi ** 2) * np.sin(np.pi * x_arr) + 1.0

elm_arr = neural_mlp.DifferentiableMLP1D(n_hidden=24, seed=11).fit_elm(x_arr, y_arr, lam=1e-10)
out_arr = elm_arr.forward_and_derivatives(x_arr)

# Compare ELM analytical curvature against coarse FD (h=0.25) and roundoff-corrupted FD (h=2e-7) on elm_arr:
h_coarse = 0.25
d2_coarse_fd = (
    elm_arr.forward_and_derivatives(x_arr + h_coarse)["u"]
    - 2.0 * out_arr["u"]
    + elm_arr.forward_and_derivatives(x_arr - h_coarse)["u"]
) / (h_coarse ** 2)

rmse_d2_elm = float(np.sqrt(np.mean((out_arr["d2u_dx2"] - d2y_arr_true) ** 2)))
rmse_d2_coarse = float(np.sqrt(np.mean((d2_coarse_fd - d2y_arr_true) ** 2)))
print(f"Curvature d^2y/dx^2 RMSE: Coarse Stencil FD (h=0.25) = {rmse_d2_coarse:.5f} | ELM Analytical Autodiff = {rmse_d2_elm:.5f}")
assert rmse_d2_elm < 0.25 * rmse_d2_coarse
''',
        "post3_md": r'''**What Demonstration 3 shows.** The second derivative of the fitted network, computed from the formula, has an RMSE of $0.074$ against the true second derivative; this is the error of the fit. A central difference of the same network with a step of $0.25$, far above the optimum of Demonstration 1, has $0.38$, five times larger, because of its truncation error. With a step near $10^{-4}$ the finite difference would reproduce the analytical value. The advantage of the formula is that no step has to be chosen.

---

## 4. What if: sensitivity to the parameters

How do the number of hidden random neurons $H \in \{4, 8, 12, 18, 24, 32\}$ and the ridge regularization parameter $\lambda$ govern the spectral convergence of an extreme learning machine? Let us sweep $H$ on `y_target`.''',
        "demo4_code": r'''heading("Demonstration 4: Spectral Convergence Sweep of ELM Hidden Width H")
print("Hidden Units H |   Max |u - y| |   Max |u' - y'| |   Max |u'' - y''| | Output Norm ||v||_2")
print("-" * 88)
u_errs_H = []
for H_val in [4, 8, 12, 18, 24, 32]:
    net_h = neural_mlp.DifferentiableMLP1D(n_hidden=H_val, seed=11).fit_elm(x_elm, y_target, lam=1e-10)
    ch_h = net_h.forward_and_derivatives(x_elm)
    eu = float(np.max(np.abs(ch_h["u"] - y_target)))
    edu = float(np.max(np.abs(ch_h["du_dx"] - dy_target)))
    ed2u = float(np.max(np.abs(ch_h["d2u_dx2"] - d2y_target)))
    u_errs_H.append(eu)
    print(f"{H_val:14d} | {eu:13.3e} | {edu:15.3e} | {ed2u:17.3e} | {float(np.linalg.norm(net_h.v)):19.3f}")

assert u_errs_H[-1] < 1e-4 and u_errs_H[0] > 100.0 * u_errs_H[-1]
''',
        "post4_md": r'''**What Demonstration 4 shows.** With $4$ hidden units the fit fails (largest error $1.4$). From $8$ to $32$ units the error of the function falls from $2\times 10^{-3}$ to $4\times 10^{-5}$ and that of the second derivative from $0.71$ to $0.056$. The norm of the output weights falls from $1895$ to $45$: with few units the fit is obtained by cancelling large terms, which amplifies errors in the derivatives.

---

## Inside the algorithm

Below we implement `DifferentiableMLP1D.fit_elm` by hand in pure NumPy and verify exact agreement ($< 10^{-12}$) with `engml_3_frontier.neural_mlp.DifferentiableMLP1D.fit_elm`.''',
        "inside_code": r'''heading("Inside the Algorithm: Pure-NumPy ELM Ridge Solve vs. the Library (neural_mlp.fit_elm)")
net_hand = neural_mlp.DifferentiableMLP1D(n_hidden=16, seed=77)
net_lib = neural_mlp.DifferentiableMLP1D(n_hidden=16, seed=77)
lam_9 = 1e-8

# By hand (pure NumPy):
Z_9 = x_elm[:, None] * net_hand.w[None, :] + net_hand.b[None, :]
Phi_9 = np.column_stack([np.tanh(Z_9), np.ones_like(x_elm)])
reg_9 = lam_9 * np.eye(Phi_9.shape[1])
reg_9[-1, -1] = 0.0  # unpenalized scalar bias c
theta_hand = np.linalg.solve(Phi_9.T @ Phi_9 + reg_9, Phi_9.T @ y_target)
v_hand_9, c_hand_9 = theta_hand[:-1], float(theta_hand[-1])

# Library:
net_lib.fit_elm(x_elm, y_target, lam=lam_9)

diff_v = float(np.max(np.abs(v_hand_9 - net_lib.v)))
diff_c = abs(c_hand_9 - net_lib.c)
print(f"by hand (pure NumPy) v[:4] = {np.round(v_hand_9[:4], 6)} | c = {c_hand_9:.8f}")
print(f"library               v[:4] = {np.round(net_lib.v[:4], 6)} | c = {net_lib.c:.8f}")
print(f"Max |v_hand - v_lib| = {diff_v:.3e} | |c_hand - c_lib| = {diff_c:.3e}")
assert diff_v < 1e-12 and diff_c < 1e-12
''',
        "ex1_prompt": r'''Use `mlp.fit_elm(x_elm, y_target, lam=1e-10)` with $H = 24$ hidden units (seed `11`) to fit the non-polynomial reaction profile $y(x) = \sin(\pi x) + 0.5 x^2$ on $x \in [-1, 1]$, and verify that the trained network reproduces $y(x)$ and $y'(x)$ to within $5 \times 10^{-4}$ and $10^{-2}$, respectively.''',
        "ex2_prompt": r'''Audit what happens when you fit a noisy 15-point experimental reaction profile $\tilde{y}(x) = y(x) + \varepsilon$ ($\sigma_\varepsilon = 0.05$, seed `99`) with an unregularized ELM ($\lambda = 10^{-13}$, $H = 24$) versus a physically regularized ELM ($\lambda = 10^{-4}$, $H = 24$): verify that while unregularized $\lambda = 10^{-13}$ memorizes the noisy points, its derivative prediction $u_\theta'(x)$ oscillates with $> 2.5\times$ larger derivative RMSE than $\lambda = 10^{-4}$.''',
        "ex3_prompt": r'''Implement a Sobolev-informed ELM trainer `fit_sobolev_elm(mlp, x_val, y_val, x_der, dy_der, lam=1e-10)` that stacks the value feature rows $\Phi_{ij} = \tanh(w_j x_i + b_j)$ and derivative feature rows $\Phi'_{kj} = w_j\,\mathrm{sech}^2(w_j x_k + b_j)$ into a single tall least-squares system to fit $(v, c)$ jointly to values and slopes. Verify that adding 5 slope observations reduces second-derivative error $\|u_\theta'' - y''\|_\infty$ by $> 5\times$ compared to value-only ELM when $N_v = 8$.''',
        "ex1_code": r'''print(f"ELM (H=24) max errors: u(x) = {err_u:.3e} | u'(x) = {err_du:.3e}")
assert err_u < 5e-4 and err_du < 1e-2
''',
        "ex2_code": r'''rng_9 = np.random.default_rng(99)
x_n9 = np.linspace(-1.0, 1.0, 15)
y_n9 = np.sin(np.pi * x_n9) + 0.5 * (x_n9 ** 2) + rng_9.normal(0.0, 0.05, size=15)

elm_overfit = neural_mlp.DifferentiableMLP1D(n_hidden=24, seed=11).fit_elm(x_n9, y_n9, lam=1e-13)
elm_reg = neural_mlp.DifferentiableMLP1D(n_hidden=24, seed=11).fit_elm(x_n9, y_n9, lam=1e-4)

du_overfit = elm_overfit.forward_and_derivatives(x_elm)["du_dx"]
du_reg = elm_reg.forward_and_derivatives(x_elm)["du_dx"]

rmse_du_over = float(np.sqrt(np.mean((du_overfit - dy_target) ** 2)))
rmse_du_reg = float(np.sqrt(np.mean((du_reg - dy_target) ** 2)))
print(f"Noisy 15-pt derivative RMSE: Unregularized ELM (lam=1e-13) = {rmse_du_over:.4f} | Regularized ELM (lam=1e-4) = {rmse_du_reg:.4f}")
assert rmse_du_over > 2.5 * rmse_du_reg
''',
        "ex3_code": r'''def fit_sobolev_elm(
    mlp: neural_mlp.DifferentiableMLP1D, x_val: np.ndarray, y_val: np.ndarray,
    x_der: np.ndarray, dy_der: np.ndarray, lam: float = 1e-10
) -> neural_mlp.DifferentiableMLP1D:
    xv = np.asarray(x_val, dtype=float).ravel()
    yv = np.asarray(y_val, dtype=float).ravel()
    xd = np.asarray(x_der, dtype=float).ravel()
    dyd = np.asarray(dy_der, dtype=float).ravel()

    fv = mlp.forward_and_derivatives(xv)
    fd = mlp.forward_and_derivatives(xd)
    Phi_v = np.column_stack([fv["th"], np.ones_like(xv)])
    Phi_d = np.column_stack([fd["sech2"] * mlp.w[None, :], np.zeros_like(xd)])

    A = np.vstack([Phi_v, Phi_d])
    b = np.concatenate([yv, dyd])
    reg = lam * np.eye(A.shape[1])
    reg[-1, -1] = 0.0
    theta = np.linalg.solve(A.T @ A + reg, A.T @ b)
    mlp.v = theta[:-1]
    mlp.c = float(theta[-1])
    return mlp

x_sparse_9 = np.linspace(-1.0, 1.0, 8)
y_sp_9 = np.sin(np.pi * x_sparse_9) + 0.5 * (x_sparse_9 ** 2)
x_der_9 = np.linspace(-1.0, 1.0, 5)
dy_sp_9 = np.pi * np.cos(np.pi * x_der_9) + x_der_9

elm_v_only = neural_mlp.DifferentiableMLP1D(n_hidden=16, seed=11).fit_elm(x_sparse_9, y_sp_9, lam=1e-8)
elm_sob = fit_sobolev_elm(neural_mlp.DifferentiableMLP1D(n_hidden=16, seed=11), x_sparse_9, y_sp_9, x_der_9, dy_sp_9, lam=1e-8)

e_d2_v = float(np.max(np.abs(elm_v_only.forward_and_derivatives(x_elm)["d2u_dx2"] - d2y_target)))
e_d2_sob = float(np.max(np.abs(elm_sob.forward_and_derivatives(x_elm)["d2u_dx2"] - d2y_target)))
print(f"8-Point Curvature Max Error: Value-Only ELM = {e_d2_v:.4f} | Sobolev (Value + 5 Slopes) ELM = {e_d2_sob:.4f}")
assert e_d2_sob < 0.20 * e_d2_v
''',
        "ex1_exp": r'''Because the target profile $y(x) = \sin(\pi x) + 0.5x^2$ is smooth ($C^\infty$) on $[-1, 1]$, projecting onto 24 smooth $\tanh(w_j x + b_j)$ basis functions with ridge regularization $\lambda = 10^{-10}$ achieves uniform convergence in both $H^0$ (value) and $H^1$ (first-derivative Sobolev norm).''',
        "ex2_exp": r'''The $15$ points carry noise of $0.05$. With $\lambda = 10^{-13}$ the $24$ basis functions follow the noise, and the first derivative of the fit has an RMSE of $0.42$. With $\lambda = 10^{-4}$ the output weights are kept small, the fit no longer passes through every point, and the error of the derivative is $0.14$, three times smaller. A penalty on the size of the weights acts as a penalty on roughness, which matters most for derivatives.''',
        "ex3_takeaway": r'''**Discussion.** Notice that in `Phi_d`, the intercept column corresponding to $+c$ is filled with zeros (`np.zeros_like(xd)`) because $\mathrm{d}c/\mathrm{d}x = 0$, while the hidden columns evaluate $w_j\,\mathrm{sech}^2(w_j x_k + b_j)$. With eight values alone the second derivative of the fit has a largest error of $2.37$; with five slopes added it is $0.37$. Stacking value and derivative rows trains a physics-informed extreme learning machine (PIELM) in a single linear solve.''',
    },
    {
        "num": r'''10''',
        "slug": r'''10_collocation_pinns_for_reaction_diffusion_bvps''',
        "title": r'''10. Physics-informed collocation for boundary-value problems''',
        "hook": r'''If the unknown of a linear differential equation is written as a combination of smooth basis functions, the equation at a set of points and the boundary conditions become a linear least-squares problem for the coefficients. This is the idea of a physics-informed network in its simplest form, with a fixed hidden layer of Gaussian units and no iterative training. The lecture solves the reaction–diffusion problem of a catalyst slab this way and compares the accuracy with finite differences.''',
        "objectives": [
            r'''State a linear second-order boundary-value problem with Neumann and Dirichlet conditions.''',
            r'''Derive the derivatives of Gaussian basis functions.''',
            r'''Assemble the equation at the collocation points and the weighted boundary conditions into one least-squares problem (`pinn.solve_linear_bvp_pinn`).''',
            r'''Compare the solution with the exact concentration profile of a catalyst slab and with finite differences, and examine the width of the basis functions.''',
        ],
        "theory_md": r'''## 1. Principles and governing equations

Consider steady-state diffusion and a first-order isothermal reaction $r(C) = k_1 C$ inside a porous catalyst slab of half-thickness $L$ ($\mathrm{m}$) and effective diffusivity $D_{\mathrm{eff}}$ ($\mathrm{m^2\,s^{-1}}$). Introducing dimensionless coordinate $x = z/L \in [0, 1]$, dimensionless concentration $u(x) = C(x)/C_s$, and the dimensionless **Thiele modulus** $\phi = L\sqrt{k_1/D_{\mathrm{eff}}}$, the species balance becomes the 2nd-order boundary-value problem (BVP):

$$
D_{\mathrm{eff}}\frac{\mathrm{d}^2 C}{\mathrm{d}z^2} - k_1 C = 0 \quad \Longrightarrow \quad \frac{\mathrm{d}^2 u}{\mathrm{d}x^2} - \phi^2 u(x) = 0, \qquad
u'(0) = 0 \;\;(\text{symmetry}), \quad u(1) = 1 \;\;(\text{surface}) \tag{1.1}
$$

whose exact analytical solution and dimensionless surface molar flux are:

$$
u_{\mathrm{exact}}(x) = \frac{\cosh(\phi x)}{\cosh(\phi)}, \qquad u'_{\mathrm{exact}}(1) = \phi\,\tanh(\phi) \tag{1.2}
$$

More generally, to solve any 2nd-order linear BVP $\mathcal{L}[u] (x) \equiv u''(x) + q(x)u(x) = f(x)$ on $[x_L, x_R]$ via a meshless **physics-informed collocation network**, we represent the trial field as a linear combination of $M$ smooth Gaussian radial basis functions centered at $\{c_j\}_{j=1}^M$ with width $\sigma > 0$:

$$
\hat{u}(x; \mathbf{w}) = \sum_{j=1}^M w_j\,\phi_j(x), \qquad \phi_j(x) = \exp\!\left(-\frac{(x - c_j)^2}{2\sigma^2}\right) \tag{1.3}
$$

The derivatives of each basis function are known in closed form:

$$
\phi'_j(x) = -\frac{x - c_j}{\sigma^2}\phi_j(x), \qquad
\phi''_j(x) = \left(\frac{(x - c_j)^2}{\sigma^4} - \frac{1}{\sigma^2}\right)\phi_j(x) \tag{1.4}
$$

Evaluating the residual of the differential equation at $N_c$ interior collocation nodes $\{x_i\}_{i=1}^{N_c}$ and stacking the two boundary conditions weighted by $w_{\mathrm{bc}}$ yields the $(N_c + 2)\times M$ overdetermined linear system:

$$
\mathbf{A}_{\mathrm{total}}\mathbf{w} = \mathbf{b}_{\mathrm{total}}, \qquad
\mathbf{A}_{\mathrm{total}} = \begin{pmatrix} \boldsymbol{\Phi}'' + \mathrm{diag}(\mathbf{q})\boldsymbol{\Phi} \\ w_{\mathrm{bc}}\,\mathbf{r}_{\mathrm{left}}^\top \\ w_{\mathrm{bc}}\,\mathbf{r}_{\mathrm{right}}^\top \end{pmatrix}, \qquad
\mathbf{b}_{\mathrm{total}} = \begin{pmatrix} \mathbf{f} \\ w_{\mathrm{bc}}\,g_L \\ w_{\mathrm{bc}}\,g_R \end{pmatrix} \tag{1.5}
$$''',
        "demo1_code": r'''heading("Demonstration 1: Exact Analytical Derivatives of Gaussian RBF Collocation Neurons")
sigma_10 = 0.20
c_demo = np.array([0.0, 0.5, 1.0])
x_demo = np.array([0.0, 0.25, 0.50, 0.75, 1.0])

d_mat = x_demo[:, None] - c_demo[None, :]
phi_m = np.exp(-0.5 * (d_mat ** 2) / (sigma_10 ** 2))
dphi_m = -(d_mat / (sigma_10 ** 2)) * phi_m
d2phi_m = ((d_mat ** 2) / (sigma_10 ** 4) - 1.0 / (sigma_10 ** 2)) * phi_m

print("     x |  phi(x; c=0.5) |  phi'(x; c=0.5) |  phi''(x; c=0.5)")
print("-" * 60)
for xv, p0, p1, p2 in zip(x_demo, phi_m[:, 1], dphi_m[:, 1], d2phi_m[:, 1]):
    print(f"{xv:6.2f} | {p0:14.6f} | {p1:+15.6f} | {p2:+16.6f}")

assert dphi_m[2, 1] == 0.0 and np.isclose(d2phi_m[2, 1], -1.0 / (sigma_10 ** 2), rtol=1e-15)
''',
        "post1_md": r'''**What Demonstration 1 shows.** At its centre, $x = c_j = 0.5$, a Gaussian basis function of width $\sigma = 0.2$ has the value $1$, zero slope, and a second derivative of $-1/\sigma^2 = -25$; the second derivative changes sign at a distance $\sigma$ from the centre. The centres of the basis are placed on an interval somewhat wider than the domain, so that the boundaries are covered from both sides.

---

## 2. Numerical walkthrough

Let us now solve the porous catalyst Thiele reaction–diffusion BVP (Eq. 1.1) at $\phi = 2.5$ using $N_c = 51$ collocation points on $[0, 1]$ and $M = 28$ RBF neurons on $[-0.2, 1.2]$ with $\sigma = 0.20$. We will print the concentration profile, concentration gradient, and pointwise PDE residual $r_{\mathrm{PDE}}(x) = \hat{u}''(x) - \phi^2\hat{u}(x)$ across the catalyst slab.''',
        "demo2_code": r'''heading("Demonstration 2: Porous Catalyst Thiele Collocation PINN (phi = 2.5)")
phi_10 = 2.5
x_col = np.linspace(0.0, 1.0, 51)
centers_10 = np.linspace(-0.2, 1.2, 28)

pinn_res = pinn.solve_linear_bvp_pinn(
    x_col, centers_10, sigma=0.20,
    q_coeff_fn=lambda x: np.full_like(x, -(phi_10 ** 2)),
    rhs_fn=lambda x: np.zeros_like(x),
    x_bc_left=0.0, bc_left_type="neumann", bc_left_val=0.0,
    x_bc_right=1.0, bc_right_type="dirichlet", bc_right_val=1.0,
)
pred_10 = pinn_res["predict"](x_col)
u_exact_10 = np.cosh(phi_10 * x_col) / np.cosh(phi_10)
du_exact_10 = phi_10 * np.sinh(phi_10 * x_col) / np.cosh(phi_10)

print(" x (z/L) |   u_PINN(x) |  u_exact(x) |   |u Error| |  u'_PINN(x) |  PDE Residual")
print("-" * 78)
for idx in [0, 10, 25, 40, 50]:
    xv = x_col[idx]
    up, ue = pred_10["u"][idx], u_exact_10[idx]
    dup = pred_10["du_dx"][idx]
    res_p = pred_10["d2u_dx2"][idx] - (phi_10 ** 2) * up
    print(f"{xv:8.2f} | {up:11.6f} | {ue:11.6f} | {abs(up - ue):11.3e} | {dup:+11.6f} | {res_p:+13.3e}")

max_u_err = float(np.max(np.abs(pred_10["u"] - u_exact_10)))
flux_err = abs(float(pred_10["du_dx"][-1]) - float(du_exact_10[-1]))
print(f"\nMax profile error = {max_u_err:.3e} | Surface flux error = {flux_err:.3e} | pde rms residual = {pinn_res['pde_rms_residual']:.3e}")
assert max_u_err < 2e-5 and flux_err < 1e-4
''',
        "post2_md": r'''**What Demonstration 2 shows.** The unknown is a linear combination of $28$ Gaussian basis functions with fixed centres and widths, a network with one fixed hidden layer. Its weights are determined by linear least squares from the differential equation $u'' - \phi^2 u = 0$ at $51$ collocation points and the two boundary conditions; no value of the solution inside the slab is used. The solution agrees with $\cosh(\phi x)/\cosh\phi$ to $3\times 10^{-8}$, the flux at the surface to $2\times 10^{-7}$, and the residual of the equation is $2\times 10^{-6}$. Because the equation is linear and the hidden layer is fixed, no iterative training is needed.

---

## 3. Worked case study

To compare the collocation method with a classical one, the problem $u'' = -\pi^2\sin\pi x$ with $u(0) = u(1) = 0$, whose solution is $\sin\pi x$ (the temperature in a slab with a sinusoidal heat source), is solved with $28$ Gaussian basis functions and with second-order finite differences on $28$ nodes.''',
        "demo3_code": r'''heading("Demonstration 3: 28-Neuron Meshless PINN vs. 28-Node Second-Order Finite-Difference Mesh")
# 1. Solve internal heat generation u''(x) = -pi^2 sin(pi*x), u(0)=0, u(1)=0 via PINN:
pinn_heat = pinn.solve_linear_bvp_pinn(
    x_col, centers_10, sigma=0.20,
    q_coeff_fn=lambda x: np.zeros_like(x),
    rhs_fn=lambda x: -(np.pi ** 2) * np.sin(np.pi * x),
    x_bc_left=0.0, bc_left_type="dirichlet", bc_left_val=0.0,
    x_bc_right=1.0, bc_right_type="dirichlet", bc_right_val=0.0,
)
err_pinn_heat = float(np.max(np.abs(pinn_heat["predict"](x_col)["u"] - np.sin(np.pi * x_col))))

# 2. Solve the exact same BVP on a 28-node 2nd-order Finite-Difference grid:
N_fd = 28
x_fd = np.linspace(0.0, 1.0, N_fd)
h_m = float(x_fd[1] - x_fd[0])
n_int = N_fd - 2
A_fd = (-2.0 * np.eye(n_int) + np.eye(n_int, k=1) + np.eye(n_int, k=-1)) / (h_m ** 2)
b_fd = -(np.pi ** 2) * np.sin(np.pi * x_fd[1:-1])
u_fd_int = np.linalg.solve(A_fd, b_fd)
err_fd_heat = float(np.max(np.abs(u_fd_int - np.sin(np.pi * x_fd[1:-1]))))

print(f"28-Node 2nd-Order Finite-Difference BVP Max Error : {err_fd_heat:.3e}")
print(f"28-Neuron Meshless Collocation PINN BVP Max Error : {err_pinn_heat:.3e}")
assert err_pinn_heat < 1e-5 and err_pinn_heat < 0.01 * err_fd_heat
''',
        "post3_md": r'''**What Demonstration 3 shows.** For $u'' = -\pi^2\sin\pi x$ with $u(0) = u(1) = 0$, the collocation solution with $28$ basis functions has an error of $5\times 10^{-11}$, and second-order finite differences on $28$ nodes have $1.1\times 10^{-3}$. The comparison is between a method whose error falls faster than any power of the number of unknowns, for a smooth solution, and one whose error falls as its square. The price is a dense and ill-conditioned matrix, which is why the library solves the least-squares problem by singular value decomposition; and the accuracy is lost if the solution is not smooth.

---

## 4. What if: sensitivity to the parameters

The width $\sigma$ of the basis functions is the main parameter of the method. It is varied over $\{0.03, 0.08, 0.15, 0.22, 0.40\}$ for the problem of Demonstration 2; the spacing of the centres is $0.052$.''',
        "demo4_code": r'''heading("Demonstration 4: Sweeping RBF Basis Width sigma on the Thiele Catalyst BVP")
print(f"{'RBF Width sigma':>15s} | {'Max Profile Error':>17s} | {'Surface Flux Error':>18s} | {'pde rms Residual':>16s} | {'Regime':>24s}")
print("-" * 100)
errs_sig = {}
for sig_v in [0.03, 0.08, 0.15, 0.22, 0.40]:
    sol_s = pinn.solve_linear_bvp_pinn(
        x_col, centers_10, sigma=sig_v,
        q_coeff_fn=lambda x: np.full_like(x, -(phi_10 ** 2)),
        rhs_fn=lambda x: np.zeros_like(x),
        x_bc_left=0.0, bc_left_type="neumann", bc_left_val=0.0,
        x_bc_right=1.0, bc_right_type="dirichlet", bc_right_val=1.0,
    )
    pr_s = sol_s["predict"](x_col)
    eu_s = float(np.max(np.abs(pr_s["u"] - u_exact_10)))
    ef_s = abs(float(pr_s["du_dx"][-1]) - float(du_exact_10[-1]))
    errs_sig[sig_v] = eu_s
    reg_s = "basis functions do not overlap" if sig_v < 0.05 else ("Spectral Sweet Spot" if 0.14 <= sig_v <= 0.25 else "Sub-optimal")
    print(f"{sig_v:15.2f} | {eu_s:17.3e} | {ef_s:18.3e} | {sol_s['pde_rms_residual']:16.3e} | {reg_s:>24s}")

assert errs_sig[0.22] < 3e-5 and errs_sig[0.03] > 1000.0 * errs_sig[0.22]
''',
        "post4_md": r'''**What Demonstration 4 shows.** With $\sigma = 0.03$, less than the spacing of the centres ($1.4/27 = 0.052$), neighbouring basis functions do not overlap and the method fails (error $0.64$). With $\sigma = 0.08$ the error is $2\times 10^{-6}$, and for $\sigma$ between $0.15$ and $0.40$, three to eight times the spacing, it is between $1\times 10^{-8}$ and $4\times 10^{-8}$. The width must be a few times the spacing of the centres; beyond that the result is not sensitive to it in this problem.

---

## Inside the algorithm

Below we assemble the collocation PDE + BC linear system (Eq. 1.5) from scratch in pure NumPy and verify exact agreement ($< 10^{-12}$) against `engml_3_frontier.pinn.solve_linear_bvp_pinn`.''',
        "inside_code": r'''heading("Inside the Algorithm: Pure-NumPy Collocation PINN Operator Assembly vs. the Library (pinn)")
xc_10 = x_col
c_10 = centers_10
s2_10 = 0.20 ** 2
s4_10 = s2_10 ** 2
w_bc_10 = 1000.0

def eval_rbf_hand(x_pts: np.ndarray):
    d = x_pts[:, None] - c_10[None, :]
    p = np.exp(-0.5 * (d ** 2) / s2_10)
    dp = -(d / s2_10) * p
    d2p = ((d ** 2) / s4_10 - 1.0 / s2_10) * p
    return p, dp, d2p

phi_c, _, d2phi_c = eval_rbf_hand(xc_10)
q_v = np.full_like(xc_10, -(phi_10 ** 2))
f_v = np.zeros_like(xc_10)
A_pde_hand = d2phi_c + q_v[:, None] * phi_c

phi_b, dphi_b, _ = eval_rbf_hand(np.array([0.0, 1.0]))
A_tot_hand = np.vstack([A_pde_hand, w_bc_10 * dphi_b[0], w_bc_10 * phi_b[1]])
b_tot_hand = np.concatenate([f_v, [0.0, w_bc_10 * 1.0]])
w_hand_10 = np.linalg.lstsq(A_tot_hand, b_tot_hand, rcond=None)[0]     # least squares by SVD, as in the library
u_hand_10 = phi_c @ w_hand_10

diff_w_10 = float(np.max(np.abs(w_hand_10 - pinn_res["weights"])))
diff_u_10 = float(np.max(np.abs(u_hand_10 - pred_10["u"])))
print("by hand (pure NumPy) u[:4]:", np.round(u_hand_10[:4], 8))
print("library               u[:4]:", np.round(pred_10["u"][:4], 8))
print(f"Max |w_hand - w_lib| = {diff_w_10:.3e} | Max |u_hand - u_lib| = {diff_u_10:.3e}")
assert diff_w_10 < 1e-9 and diff_u_10 < 1e-12
''',
        "ex1_prompt": r'''Use `solve_linear_bvp_pinn` to solve the 1-D Fourier heat conduction equation with spatially varying internal heat generation $u''(x) = -\pi^2 \sin(\pi x)$ on $x \in [0, 1]$ with isothermal Dirichlet boundaries $u(0) = 0, u(1) = 0$, and verify that $\hat{u}(x)$ matches $\sin(\pi x)$ to within $10^{-5}$.''',
        "ex2_prompt": r'''Audit **soft boundary-condition penalty starvation**: solve the Thiele BVP ($\phi = 2.5$) with `solve_linear_bvp_pinn` when the boundary weight `bc_weight` is set way too small (`bc_weight = 1e-7`) versus properly weighted (`bc_weight = 1000.0`). Verify that when `bc_weight = 1e-7`, the normal-equation solver sacrifices the Dirichlet boundary $u(1) = 1$ in favor of the trivial interior PDE solution $u(x) \approx 0$, producing $> 0.90$ error at $x = 1$.''',
        "ex3_prompt": r'''Implement a Robin / external mass-transfer BVP solver `solve_robin_catalyst_pinn(x_colloc, centers, sigma, phi, Biot_m)` for a catalyst slab with external film mass-transfer resistance (Biot number $\mathrm{Bi}_m = k_c L / D_{\mathrm{eff}}$), where the right boundary condition at $x = 1$ is the Robin flux balance $u'(1) + \mathrm{Bi}_m\,u(1) = \mathrm{Bi}_m$. Verify that as $\mathrm{Bi}_m \to \infty$ ($\mathrm{Bi}_m = 5000$), the Robin solution converges to the Dirichlet solution $\cosh(\phi x)/\cosh(\phi)$ within $2\times 10^{-3}$, and that at $\mathrm{Bi}_m = 2.0$, the surface concentration matches the exact analytical value $u(1) = \frac{\mathrm{Bi}_m}{\mathrm{Bi}_m + \phi\tanh(\phi)}$ to $< 5\times 10^{-5}$.''',
        "ex1_code": r'''u_sin_pred = pinn_heat["predict"](x_col)["u"]
err_sin = float(np.max(np.abs(u_sin_pred - np.sin(np.pi * x_col))))
print(f"PINN internal heat generation max error vs sin(pi*x): {err_sin:.3e}")
assert err_sin < 1e-5
''',
        "ex2_code": r'''sol_starved = pinn.solve_linear_bvp_pinn(
    x_col, centers_10, sigma=0.20,
    q_coeff_fn=lambda x: np.full_like(x, -(phi_10 ** 2)),
    rhs_fn=lambda x: np.zeros_like(x),
    x_bc_left=0.0, bc_left_type="neumann", bc_left_val=0.0,
    x_bc_right=1.0, bc_right_type="dirichlet", bc_right_val=1.0,
    bc_weight=1e-7,
)
u_starved = sol_starved["predict"](x_col)["u"]
bc1_err_starved = abs(float(u_starved[-1]) - 1.0)
print(f"Starved BC weight (1e-7): predicted u(1) = {u_starved[-1]:.6f} (Boundary error = {bc1_err_starved:.4f} -> Trivial zero collapse)")
assert bc1_err_starved > 0.90
''',
        "ex3_code": r'''def solve_robin_catalyst_pinn(
    x_colloc: np.ndarray, centers: np.ndarray, sigma: float, phi: float, Biot_m: float, bc_weight: float = 1000.0
) -> dict:
    xc = np.asarray(x_colloc, dtype=float).ravel()
    c = np.asarray(centers, dtype=float).ravel()
    s2, s4 = sigma ** 2, sigma ** 4

    def b_eval(xp):
        d = xp[:, None] - c[None, :]
        p = np.exp(-0.5 * (d ** 2) / s2)
        return p, -(d / s2) * p, ((d ** 2) / s4 - 1.0 / s2) * p

    pc, _, d2pc = b_eval(xc)
    A_pde = d2pc - (phi ** 2) * pc
    pb, dpb, _ = b_eval(np.array([0.0, 1.0]))
    row_left = dpb[0]                      # u'(0) = 0
    row_right = dpb[1] + Biot_m * pb[1]    # u'(1) + Bi_m * u(1) = Bi_m
    A_tot = np.vstack([A_pde, bc_weight * row_left, bc_weight * row_right])
    b_tot = np.concatenate([np.zeros_like(xc), [0.0, bc_weight * Biot_m]])
    w = np.linalg.solve(A_tot.T @ A_tot + 1e-12 * np.eye(len(c)), A_tot.T @ b_tot)
    return {"u": pc @ w, "u_surf": float((pb[1] @ w))}

rob_2 = solve_robin_catalyst_pinn(x_col, centers_10, 0.20, phi_10, Biot_m=2.0)
rob_inf = solve_robin_catalyst_pinn(x_col, centers_10, 0.20, phi_10, Biot_m=5000.0)
u_surf_exact_2 = 2.0 / (2.0 + phi_10 * np.tanh(phi_10))

print(f"Robin PINN (Bi_m=2.0)  surface u(1) = {rob_2['u_surf']:.6f} (Exact = {u_surf_exact_2:.6f})")
print(f"Robin PINN (Bi_m=5000) max diff vs Dirichlet cosh(phi*x)/cosh(phi) = {np.max(np.abs(rob_inf['u'] - u_exact_10)):.3e}")
assert abs(rob_2["u_surf"] - u_surf_exact_2) < 5e-5
assert float(np.max(np.abs(rob_inf["u"] - u_exact_10))) < 2e-3
''',
        "ex1_exp": r'''Setting $q(x) = 0$ and $f(x) = -\pi^2\sin(\pi x)$ reduces the collocation operator to Poisson's equation $\boldsymbol{\Phi}''\mathbf{w} = \mathbf{f}$ subject to $\boldsymbol{\phi}(0)^\top\mathbf{w} = 0$ and $\boldsymbol{\phi}(1)^\top\mathbf{w} = 0$, recovering the exact half-sine temperature profile to $5\times 10^{-11}$.''',
        "ex2_exp": r'''Notice that $u(x) \equiv 0$ satisfies both the homogeneous PDE $u'' - \phi^2 u = 0$ on all 51 interior collocation points and the left symmetry boundary $u'(0) = 0$. Only the inhomogeneous right boundary condition $u(1) = 1$ drives a non-zero solution. With $w_{\mathrm{bc}} = 10^{-7}$ this equation has almost no weight, and the least-squares solution is $u(x) \approx 0$, with $u(1) = 0.0019$ in place of $1$, motivating the Hard-BC Lagaris ansatz of Lecture 11.''',
        "ex3_takeaway": r'''**Discussion.** At the external catalyst surface $x = 1$, continuity of molar flux requires $D_{\mathrm{eff}}\frac{\mathrm{d}C}{\mathrm{d}z}(L) = k_c(C_b - C(L))$, or in dimensionless form $u'(1) + \mathrm{Bi}_m u(1) = \mathrm{Bi}_m$. Because $\hat{u}(x) = \boldsymbol{\phi}(x)^\top\mathbf{w}$ is linear in $\mathbf{w}$, the Robin boundary condition is simply the linear row $(\boldsymbol{\phi}'(1) + \mathrm{Bi}_m\boldsymbol{\phi}(1))^\top\mathbf{w} = \mathrm{Bi}_m$.''',
    },
    {
        "num": r'''11''',
        "slug": r'''11_hard_boundary_ansatze_and_stiff_pinn_diagnostics''',
        "title": r'''11. Boundary conditions built into the trial function''',
        "hook": r'''In Lecture 10 the boundary conditions were additional equations with a weight that had to be chosen. A trial function can instead be constructed to satisfy them for any value of its coefficients, so that only the differential equation remains to be fitted. The lecture builds such a trial function for the catalyst slab, computes the effectiveness factor over the whole range of the Thiele modulus, and compares the two ways of imposing boundary conditions.''',
        "objectives": [
            r'''Construct a trial function that satisfies both boundary conditions for any coefficients.''',
            r'''Solve the reaction–diffusion problem with it (`pinn.solve_hard_bc_thiele_pinn`).''',
            r'''Compute the effectiveness factor and check it against $\tanh\phi/\phi$ and its two limits.''',
            r'''Compare boundary conditions built into the trial function with boundary conditions imposed as weighted equations.''',
        ],
        "theory_md": r'''## 1. Principles and governing equations

### 1.1 The Lagaris Hard-Boundary Trial Ansatz (1998)
To solve $u''(x) - \phi^2 u(x) = 0$ on $x \in [0, 1]$ subject to centerline symmetry $u'(0) = 0$ and surface concentration $u(1) = 1$ **without boundary penalty weights**, we construct a trial family $\hat{u}(x; \mathbf{w})$ using even-degree basis functions $\psi_k(x) = x^{2k} - 1$ for $k = 1, 2, \dots, M$:

$$
\hat{u}(x; \mathbf{w}) = 1 + \sum_{k=1}^M w_k\,\psi_k(x) = 1 + \sum_{k=1}^M w_k\left(x^{2k} - 1\right) \tag{1.1}
$$

Let us check the boundary conditions for **any arbitrary weight vector** $\mathbf{w} \in \mathbb{R}^M$:
1. **Left symmetry boundary ($x = 0$):** $\psi'_k(x) = 2k\,x^{2k-1} \implies \psi'_k(0) = 0 \implies \hat{u}'(0; \mathbf{w}) \equiv 0$ identically.
2. **Right surface boundary ($x = 1$):** $\psi_k(1) = 1^{2k} - 1 = 0 \implies \hat{u}(1; \mathbf{w}) = 1 + 0 \equiv 1$ identically.

Substituting Eq. (1.1) into the differential equation $u''(x) - \phi^2 u(x) = 0$ moves the constant $+1$ term to the right-hand side and leaves an **unconstrained** interior linear system at collocation points $\{x_i\}_{i=1}^{N_c}$:

$$
\sum_{k=1}^M \left[\psi''_k(x_i) - \phi^2\psi_k(x_i)\right]w_k = \phi^2, \qquad
\psi''_k(x) = 2k(2k-1)x^{2k-2} \tag{1.2}
$$

### 1.2 The Porous Catalyst Effectiveness Factor $\eta(\phi)$
In chemical reaction engineering, the **effectiveness factor** $\eta \in (0, 1]$ is defined as the ratio of the actual diffusion-limited reaction rate inside the pellet to the ideal reaction rate if the entire pellet interior were exposed to the surface concentration $C_s$ ($u \equiv 1$):

$$
\eta(\phi) = \frac{\int_0^1 k_1 C(x)\,\mathrm{d}x}{k_1 C_s} = \int_0^1 u(x)\,\mathrm{d}x = \frac{1}{\phi^2}\int_0^1 u''(x)\,\mathrm{d}x = \frac{u'(1) - u'(0)}{\phi^2} = \frac{u'(1)}{\phi^2} = \frac{\tanh(\phi)}{\phi} \tag{1.3}
$$

Look at the two physical asymptotes of Eq. (1.3):
- **Reaction-controlled regime ($\phi \ll 1$):** Diffusion is fast relative to reaction; $u(x) \approx 1$ throughout the pellet and $\eta(\phi) = 1 - \frac{1}{3}\phi^2 + \mathcal{O}(\phi^4) \to 1$.
- **Diffusion-limited regime ($\phi \gg 1$):** Reactant is consumed in a thin boundary layer of thickness $\delta \sim 1/\phi$ near $x = 1$, so that $u(x) \approx 0$ near the centre $x = 0$, and $\eta(\phi) \sim \frac{1}{\phi}$ (so $\phi\,\eta(\phi) \to 1$).''',
        "demo1_code": r'''heading("Demonstration 1: Verifying Exact Floating-Point Boundary Satisfaction for Arbitrary Random Weights")
rng_11 = np.random.default_rng(2026)
ks_11 = np.arange(1, 9, dtype=float)

print("Random Weight Trial # |    ||w||_2 |  Centerline Slope u'(0) |  Surface Value u(1) - 1")
print("-" * 86)
for trial_i in range(1, 6):
    w_rand = rng_11.normal(0.0, 10.0, size=len(ks_11))
    u_at_1 = 1.0 + float(np.sum(((1.0 ** (2.0 * ks_11)) - 1.0) * w_rand))
    du_at_0 = float(np.sum((2.0 * ks_11) * (0.0 ** (2.0 * ks_11 - 1.0)) * w_rand))
    print(f"{trial_i:21d} | {np.linalg.norm(w_rand):10.4f} | {du_at_0:23.1e} | {u_at_1 - 1.0:23.1e}")
    assert du_at_0 == 0.0 and abs(u_at_1 - 1.0) == 0.0
''',
        "post1_md": r'''**What Demonstration 1 shows.** The trial function is built so that it satisfies both boundary conditions for any weights. For five random weight vectors, with norms between $11$ and $33$, the slope at the centre and the value at the surface minus one are exactly zero in floating-point arithmetic.

---

## 2. Numerical walkthrough

Let us now solve the Thiele BVP across $\phi \in \{0.5, 2.0, 4.0\}$ using `pinn.solve_hard_bc_thiele_pinn(x_col, phi, n_modes=10)` and inspect how the fitted even-polynomial mode weights $w_1, w_2, \dots, w_M$ decay spectrally like the Taylor coefficients of $\cosh(\phi x)/\cosh(\phi)$.''',
        "demo2_code": r'''heading("Demonstration 2: Hard-BC Lagaris PINN Solution & Spectral Decay of Mode Weights w_k")
x_col_11 = np.linspace(0.0, 1.0, 61)
for phi_val in [0.5, 2.0, 4.0]:
    hard_sol = pinn.solve_hard_bc_thiele_pinn(x_col_11, phi=phi_val, n_modes=10)
    pred = hard_sol["predict"](np.array([0.0, 1.0]))
    eta_exact = float(np.tanh(phi_val) / phi_val)
    eta_err = abs(hard_sol["effectiveness_factor"] - eta_exact)
    bc_left_err = abs(float(pred["du_dx"][0]))
    bc_right_err = abs(float(pred["u"][1]) - 1.0)
    w_abs = np.abs(hard_sol["weights"])
    print(f"phi = {phi_val:3.1f} | eta_PINN = {hard_sol['effectiveness_factor']:.7f} (exact = {eta_exact:.7f}, err = {eta_err:.2e}) | |w_1|={w_abs[0]:.3e} -> |w_10|={w_abs[-1]:.3e}")
    assert eta_err < 1e-7 and bc_left_err == 0.0 and bc_right_err < 1e-15
''',
        "post2_md": r'''**What Demonstration 2 shows.** With ten modes the effectiveness factor agrees with the exact $\tanh\phi/\phi$ to $2\times 10^{-16}$ at $\phi = 0.5$ and to $7\times 10^{-15}$ at $\phi = 4$. The weights of the modes fall from $|w_1| = 0.53$ to $|w_{10}| = 9\times 10^{-14}$ at $\phi = 2$, and to $2\times 10^{-8}$ at $\phi = 4$: the steeper the profile, the more modes it needs.

---

## 3. Worked case study

Let us compare our 10-mode Hard-BC Lagaris PINN against the 28-neuron Soft-BC RBF PINN across low, moderate, and stiff Thiele moduli $\phi \in \{0.5, 1.5, 3.0, 5.0\}$ on both boundary satisfaction and effectiveness-factor accuracy.''',
        "demo3_code": r'''heading("Demonstration 3: Hard-BC Lagaris PINN (10 Modes) vs. Soft-BC Collocation PINN (28 Neurons)")
centers_11 = np.linspace(-0.2, 1.2, 28)
print(f"{'phi':>5s} | {'Exact eta(phi)':>14s} | {'Hard-BC eta Err':>15s} | {'Hard-BC Max BC Err':>18s} | {'Soft-BC eta Err':>15s} | {'Soft-BC Max BC Err':>18s}")
print("-" * 98)
for pv in [0.5, 1.5, 3.0, 5.0]:
    eta_ex = float(np.tanh(pv) / pv)
    h_sol = pinn.solve_hard_bc_thiele_pinn(x_col_11, phi=pv, n_modes=10)
    h_bc = h_sol["predict"](np.array([0.0, 1.0]))
    h_bc_err = max(abs(float(h_bc["du_dx"][0])), abs(float(h_bc["u"][1]) - 1.0))
    h_eta_err = abs(h_sol["effectiveness_factor"] - eta_ex)

    s_sol = pinn.solve_linear_bvp_pinn(
        x_col_11, centers_11, sigma=0.20,
        q_coeff_fn=lambda x, p=pv: np.full_like(x, -(p ** 2)),
        rhs_fn=lambda x: np.zeros_like(x),
        x_bc_left=0.0, bc_left_type="neumann", bc_left_val=0.0,
        x_bc_right=1.0, bc_right_type="dirichlet", bc_right_val=1.0,
    )
    s_bc = s_sol["predict"](np.array([0.0, 1.0]))
    s_bc_err = max(abs(float(s_bc["du_dx"][0])), abs(float(s_bc["u"][1]) - 1.0))
    s_eta = float(s_bc["du_dx"][1]) / (pv ** 2)
    s_eta_err = abs(s_eta - eta_ex)
    print(f"{pv:5.1f} | {eta_ex:14.7f} | {h_eta_err:15.3e} | {h_bc_err:18.3e} | {s_eta_err:15.3e} | {s_bc_err:18.3e}")
    assert h_eta_err < s_eta_err and h_bc_err < 1e-15
''',
        "post3_md": r'''**What Demonstration 3 shows.** With boundary conditions built into the trial function and ten modes, the error of the effectiveness factor is between $2\times 10^{-16}$ and $3\times 10^{-14}$. With boundary conditions imposed as weighted equations and $28$ Gaussian basis functions (Lecture 10), it is between $2\times 10^{-8}$ and $3\times 10^{-7}$, and the boundary conditions are satisfied to $4\times 10^{-11}$ or better. Both are accurate enough for any practical use; the first uses fewer unknowns and needs no weight for the boundary equations.

---

## 4. What if: sensitivity to the parameters

Let us sweep the Thiele modulus $\phi \in \{0.1, 0.5, 1.0, 2.0, 5.0, 8.0\}$ across the transition from the **reaction-controlled kinetic regime** ($\phi \ll 1$, where reactant penetrates all the way to the pellet center $u(0) \approx 1$ and $\eta \to 1$) to the **diffusion-controlled boundary-layer regime** ($\phi \gg 1$, where the pellet core is starved of reactant $u(0) \to 0$ and $\phi\,\eta(\phi) \to 1$).''',
        "demo4_code": r'''heading("Demonstration 4: Reaction-Controlled to Diffusion-Limited Catalyst Regime Transition")
phis_11 = [0.1, 0.5, 1.0, 2.0, 5.0, 8.0]
print(f"{'phi':>5s} | {'Center Conc u(0)':>16s} | {'Effectiveness eta':>17s} | {'Asymptote phi*eta':>17s} | {'Controlling Physical Regime':>28s}")
print("-" * 94)
etas_11 = []
for pv in phis_11:
    sol_p = pinn.solve_hard_bc_thiele_pinn(x_col_11, phi=pv, n_modes=12)
    u0_p = float(sol_p["predict"](np.array([0.0]))["u"][0])
    eta_p = sol_p["effectiveness_factor"]
    etas_11.append(eta_p)
    regime_p = "Reaction-Controlled (eta~1)" if pv <= 0.5 else ("Transition Regime" if pv <= 2.0 else "Diffusion-Limited (eta~1/phi)")
    print(f"{pv:5.1f} | {u0_p:16.6f} | {eta_p:17.6f} | {pv * eta_p:17.6f} | {regime_p:>28s}")

assert all(etas_11[i] > etas_11[i + 1] for i in range(len(etas_11) - 1))
assert etas_11[0] > 0.996 and abs(5.0 * etas_11[4] - 1.0) < 1e-4
''',
        "post4_md": r'''**What Demonstration 4 shows.** At $\phi = 0.1$ the concentration at the centre is $0.995$ and the effectiveness factor $0.997$: the reaction is slow compared with diffusion and the whole slab is used. At $\phi = 8$ the concentration at the centre is $7\times 10^{-4}$, the reaction takes place in a layer near the surface, and $\phi\,\eta = 1.000000$, the limit $\eta = 1/\phi$ of strong diffusion limitation.

---

## Inside the algorithm

Below we implement `solve_hard_bc_thiele_pinn` from scratch in pure NumPy and verify exact agreement ($< 10^{-12}$) against `engml_3_frontier.pinn.solve_hard_bc_thiele_pinn`.''',
        "inside_code": r'''heading("Inside the Algorithm: Pure-NumPy Hard-BC Lagaris Ansatz vs. the Library (pinn)")
phi_chk11 = 2.5
n_m11 = 10
ks_c = np.arange(1, n_m11 + 1, dtype=float)

# By hand (pure NumPy):
psi_hand = (x_col_11[:, None] ** (2.0 * ks_c[None, :])) - 1.0
d2psi_hand = (2.0 * ks_c[None, :]) * (2.0 * ks_c[None, :] - 1.0) * (x_col_11[:, None] ** (2.0 * ks_c[None, :] - 2.0))
A_hand_11 = d2psi_hand - (phi_chk11 ** 2) * psi_hand
b_hand_11 = np.full_like(x_col_11, phi_chk11 ** 2)
w_hand_11 = np.linalg.lstsq(A_hand_11, b_hand_11, rcond=None)[0]
u_hand_11 = 1.0 + psi_hand @ w_hand_11
eta_hand_11 = float(((2.0 * ks_c) @ w_hand_11) / (phi_chk11 ** 2))

# Library:
lib_11 = pinn.solve_hard_bc_thiele_pinn(x_col_11, phi=phi_chk11, n_modes=n_m11)
u_lib_11 = lib_11["predict"](x_col_11)["u"]

diff_w11 = float(np.max(np.abs(w_hand_11 - lib_11["weights"])))
diff_u11 = float(np.max(np.abs(u_hand_11 - u_lib_11)))
diff_eta11 = abs(eta_hand_11 - lib_11["effectiveness_factor"])
print(f"by hand (pure NumPy) eta = {eta_hand_11:.10f} | w[:3] = {np.round(w_hand_11[:3], 6)}")
print(f"library               eta = {lib_11['effectiveness_factor']:.10f} | w[:3] = {np.round(lib_11['weights'][:3], 6)}")
print(f"Max diffs: |w| = {diff_w11:.3e} | |u| = {diff_u11:.3e} | |eta| = {diff_eta11:.3e}")
assert max(diff_w11, diff_u11, diff_eta11) < 1e-12
''',
        "ex1_prompt": r'''Sweep $\phi \in \{0.1, 0.5, 1.0, 2.0, 5.0\}$ using `solve_hard_bc_thiele_pinn(..., n_modes=10)` and verify that the computed effectiveness factor $\eta(\phi)$ is strictly decreasing, approaches the reaction-controlled limit $\eta(0.1) > 0.996$, and satisfies the diffusion-limited asymptote $|\phi\,\eta(5.0) - 1| < 10^{-4}$.''',
        "ex2_prompt": r'''Audit **under-parameterized polynomial truncation at high Thiele modulus ($\phi = 8.0$)**: compare a 2-mode quartic hard-BC ansatz (`n_modes=2`) against a 12-mode hard-BC ansatz (`n_modes=12`) at $\phi = 8.0$. Verify that while `n_modes=2` still satisfies the boundary conditions $u'(0)=0, u(1)=1$ identically, it fails to resolve the thin surface boundary layer ($\delta \sim 1/8 = 0.125$) with $> 10^5\times$ larger PDE residual and $> 0.15$ profile error.''',
        "ex3_prompt": r'''Implement a Lagaris hard-BC PINN `solve_hard_bc_spherical_pellet(x_colloc, phi, n_modes=10)` for a **spherical catalyst pellet** where the radial reaction–diffusion equation on $r \in (0, 1]$ is $u''(r) + \frac{2}{r}u'(r) - \phi^2 u(r) = 0$ with $u'(0) = 0, u(1) = 1$ (exact solution $u_{\mathrm{sphere}}(r) = \frac{\sinh(\phi r)}{r\sinh(\phi)}$ and spherical effectiveness factor $\eta_{\mathrm{sphere}}(\phi) = \frac{3}{\phi^2}(\phi\coth\phi - 1)$). Hint: for $\psi_k(r) = r^{2k} - 1$, notice that $\psi''_k(r) + \frac{2}{r}\psi'_k(r) = 2k(2k + 1)r^{2k-2}$ has no $1/r$ singularity at $r = 0$. Verify your solver at $\phi = 2.5$ against $u_{\mathrm{sphere}}(r)$ and $\eta_{\mathrm{sphere}}(2.5)$ to within $10^{-7}$.''',
        "ex1_code": r'''phis_e1 = [0.1, 0.5, 1.0, 2.0, 5.0]
etas_e1 = [pinn.solve_hard_bc_thiele_pinn(x_col_11, phi=p, n_modes=10)["effectiveness_factor"] for p in phis_e1]
for p, e in zip(phis_e1, etas_e1):
    print(f"Thiele modulus phi = {p:3.1f} | Effectiveness factor eta = {e:.6f} | phi * eta = {p*e:.6f}")
assert all(etas_e1[i] > etas_e1[i + 1] for i in range(len(etas_e1) - 1))
assert etas_e1[0] > 0.996 and abs(5.0 * etas_e1[-1] - 1.0) < 1e-4
''',
        "ex2_code": r'''sol_2mode = pinn.solve_hard_bc_thiele_pinn(x_col_11, phi=8.0, n_modes=2)
sol_12mode = pinn.solve_hard_bc_thiele_pinn(x_col_11, phi=8.0, n_modes=12)
u_true_8 = np.cosh(8.0 * x_col_11) / np.cosh(8.0)
err_2m = float(np.max(np.abs(sol_2mode["predict"](x_col_11)["u"] - u_true_8)))
err_12m = float(np.max(np.abs(sol_12mode["predict"](x_col_11)["u"] - u_true_8)))
print("At phi = 8.0:")
print(f"  2-mode hard-BC ansatz  : Max profile error = {err_2m:.4f} | pde rms = {sol_2mode['pde_rms_residual']:.3f}")
print(f"  12-mode hard-BC ansatz : Max profile error = {err_12m:.3e} | pde rms = {sol_12mode['pde_rms_residual']:.3e}")
assert err_2m > 0.05 and err_12m < 2e-5 and sol_2mode["pde_rms_residual"] > 1e6 * sol_12mode["pde_rms_residual"]
''',
        "ex3_code": r'''def solve_hard_bc_spherical_pellet(x_colloc: np.ndarray, phi: float, n_modes: int = 10) -> dict:
    rc = np.asarray(x_colloc, dtype=float).ravel()
    ks = np.arange(1, n_modes + 1, dtype=float)
    psi = (rc[:, None] ** (2.0 * ks[None, :])) - 1.0
    # Spherical Laplacian (d^2/dr^2 + (2/r) d/dr)(r^(2k) - 1) = [2k(2k-1) + 4k] r^(2k-2) = 2k(2k+1) r^(2k-2)
    lap_psi = (2.0 * ks[None, :]) * (2.0 * ks[None, :] + 1.0) * (rc[:, None] ** (2.0 * ks[None, :] - 2.0))
    A = lap_psi - (phi ** 2) * psi
    b = np.full_like(rc, phi ** 2)
    w = np.linalg.lstsq(A, b, rcond=None)[0]
    u_pred = 1.0 + psi @ w
    du_1 = float((2.0 * ks) @ w)
    eta_sph = 3.0 * du_1 / (phi ** 2)
    return {"u": u_pred, "eta_sphere": eta_sph, "weights": w}

sph_sol = solve_hard_bc_spherical_pellet(x_col_11, phi=2.5, n_modes=10)
r_safe = np.where(x_col_11 == 0.0, 1e-12, x_col_11)
u_sph_exact = np.where(x_col_11 == 0.0, 2.5 / np.sinh(2.5), np.sinh(2.5 * r_safe) / (r_safe * np.sinh(2.5)))
eta_sph_exact = (3.0 / (2.5 ** 2)) * (2.5 / np.tanh(2.5) - 1.0)

err_u_sph = float(np.max(np.abs(sph_sol["u"] - u_sph_exact)))
err_eta_sph = abs(sph_sol["eta_sphere"] - eta_sph_exact)
print(f"Spherical pellet PINN (phi=2.5): eta = {sph_sol['eta_sphere']:.8f} (Exact = {eta_sph_exact:.8f})")
print(f"Max spherical profile error = {err_u_sph:.3e} | Effectiveness error = {err_eta_sph:.3e}")
assert err_u_sph < 1e-7 and err_eta_sph < 1e-7
''',
        "ex1_exp": r'''By Taylor expansion $\tanh(\phi)/\phi = 1 - \phi^2/3 + 2\phi^4/15 - \cdots$, at $\phi = 0.1$ we have $\eta(0.1) \approx 1 - 0.01/3 = 0.996675 > 0.996$. At $\phi = 5.0$, $\tanh(5.0) = 0.9999092$, so $|5\,\eta(5.0) - 1| = 1 - \tanh(5.0) = 9.08\times 10^{-5} < 10^{-4}$.''',
        "ex2_exp": r'''A 2-mode quartic polynomial $\hat{u}(x) = 1 + w_1(x^2-1) + w_2(x^4-1)$ cannot stay flat near zero across $x \in [0, 0.7]$ and then shoot up with slope $\hat{u}'(1) = 8\tanh(8) \approx 8.0$ near $x = 1$ without dipping below zero in the interior. Checking `pde_rms_residual` immediately diagnoses under-parameterization ($11.7$ with two modes against $5\times 10^{-11}$ with twelve).''',
        "ex3_takeaway": r'''**Discussion.** In spherical coordinates, the apparent singularity $\frac{2}{r}\frac{\mathrm{d}u}{\mathrm{d}r}$ at $r = 0$ often causes finite-difference schemes to divide by zero unless L'Hôpital's rule is applied. With the even-polynomial Lagaris basis $\psi_k(r) = r^{2k} - 1$, $\frac{2}{r}\psi'_k(r) = 4k\,r^{2k-2}$ cancels $1/r$ analytically for all $k \ge 1$, giving $\nabla^2_{\mathrm{sphere}}\psi_k(r) = 2k(2k+1)r^{2k-2}$ everywhere including $r = 0$.''',
    },
]
