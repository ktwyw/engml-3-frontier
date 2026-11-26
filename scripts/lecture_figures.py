"""Figure cells of the lectures: FIGURES[num] = [(after_demo, code, caption), ...].

Each lecture has two figures of at most two panels. The code runs in the notebook after the
demonstration named first and may use its variables.
"""

FIGURES = {}

GP = 'kernels_gp.GaussianProcessRegressor'

FIGURES["00"] = [
    ("demo1", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
r_line = np.linspace(0.0, 3.0, 301); zero = np.zeros(1); w_line = np.linspace(0.0, 8.0, 401)
for name, fn, style in [("squared exponential", kernels_gp.rbf_kernel, "-"), ("Matérn-5/2", kernels_gp.matern52_kernel, "--"), ("Matérn-3/2", kernels_gp.matern32_kernel, ":")]:
    ax1.plot(r_line, fn(r_line[:, None], zero[:, None], length_scale=1.0, sigma_f=1.0)[:, 0], style, label=name)
for name, key, style in [("squared exponential", "rbf", "-"), ("Matérn-5/2", "matern52", "--"), ("Matérn-3/2", "matern32", ":")]:
    s_w = kernels_gp.bochner_spectral_density_1d(w_line, length_scale=1.0, kernel=key)
    ax2.semilogy(w_line, s_w / s_w[0], style, label=name)
ax1.set_xlabel("separation $r$"); ax1.set_ylabel("kernel $k(r)$"); ax1.legend(fontsize=9); panel_label(ax1, "(a)", x=0.03, y=0.12)
ax2.set_xlabel(r"frequency $\omega$"); ax2.set_ylabel(r"spectral density $S(\omega)/S(0)$"); ax2.set_ylim(1e-8, 2.0)
ax2.legend(fontsize=9, loc="lower left"); panel_label(ax2, "(b)", x=0.9)
plt.show()
''',
     "Three stationary kernels with unit length-scale. (a) In real space. (b) Their spectral densities: that "
     "of the squared-exponential kernel falls as a Gaussian, and those of the Matérn kernels as powers of the "
     "frequency, which is why functions drawn from them are less smooth."),
    ("demo3", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
ax1.plot(Pr_dense, Z_true, "k-", lw=1.0, label="curve behind the data")
ax1.plot(Pr_dense, mu_rbf, "--", color="C3", label="squared exponential")
ax1.plot(Pr_dense, mu_m52, "-", color="C0", label="Matérn-5/2")
ax1.plot(Pr_obs, Z_obs, "o", ms=5, color="0.3", label="data")
ax1.set_xlabel(r"reduced pressure $P_r$"); ax1.set_ylabel("compressibility factor $Z$ (synthetic)"); ax1.legend(fontsize=9, loc="lower right"); panel_label(ax1, "(a)", x=0.45)
ax2.plot(Pr_dense, mu_rbf - Z_true, "--", color="C3", label="squared exponential")
ax2.plot(Pr_dense, mu_m52 - Z_true, "-", color="C0", label="Matérn-5/2")
ax2.axhline(0.0, color="k", lw=0.8)
ax2.set_xlabel(r"reduced pressure $P_r$"); ax2.set_ylabel("prediction minus curve"); ax2.legend(fontsize=9, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2); ax2.set_title("(b)", loc="left", fontweight="bold")
plt.show()
''',
     "(a) Eight points of a synthetic curve with a sharp change of slope, and the posterior means of two "
     "Gaussian processes with the same length-scale. (b) Their errors."),
]

FIGURES["01"] = [
    ("demo1", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
x_tr_f = np.array([0.0, 0.8, 1.6]); y_tr_f = np.array([0.25, 0.710056, 0.75])
gp_f1 = kernels_gp.GaussianProcessRegressor(length_scale=0.6, sigma_f=1.25, sigma_n=1e-6, kernel="matern52").fit(x_tr_f, y_tr_f)
x_f1 = np.linspace(-1.0, 6.0, 351); mu_f1, sd_f1 = gp_f1.predict(x_f1)
ax1.fill_between(x_f1, mu_f1 - 2 * sd_f1, mu_f1 + 2 * sd_f1, color="C0", alpha=0.2, label="mean ± 2 std")
ax1.plot(x_f1, mu_f1, "-", color="C0", label="posterior mean"); ax1.plot(x_tr_f, y_tr_f, "o", color="0.2", label="data")
ax1.set_xlabel("$x$"); ax1.set_ylabel("$f(x)$"); ax1.legend(fontsize=8.5, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, columnspacing=0.8, handlelength=1.4); ax1.set_title("(a)", loc="left", fontweight="bold")
ax2.plot(x_f1, sd_f1, "-"); ax2.axhline(1.25, color="k", ls=":", lw=1.0, label=r"prior value $\sigma_f$")
ax2.set_xlabel("$x$"); ax2.set_ylabel("posterior standard deviation"); ax2.legend(fontsize=9, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2); ax2.set_title("(b)", loc="left", fontweight="bold")
plt.show()
''',
     "A Gaussian process conditioned on three points (an illustration with a Matérn-5/2 kernel, "
     "$\\ell = 0.6$ and $\\sigma_f = 1.25$). (a) The posterior mean with a band of two standard deviations. "
     "(b) The standard deviation: zero at the data, and equal to its prior value far from them."),
    ("demo3", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
ax1.fill_between(log_gd_test, mu_cy - 2 * std_cy, mu_cy + 2 * std_cy, color="C0", alpha=0.2)
ax1.plot(log_gd_test, y_true_cy, "k-", lw=1.0, label="Carreau curve (assumed parameters)")
ax1.plot(log_gd_test, mu_cy, "-", color="C0", label="Gaussian process")
ax1.plot(log_gd_test, y_poly_cy, "--", color="C3", label="cubic polynomial")
ax1.plot(log_gd_train, y_train_cy, "o", ms=4.5, color="0.3", label="data")
ax1.set_xlabel(r"$\log_{10}$ shear rate (1/s)"); ax1.set_ylabel(r"$\log_{10}$ viscosity (Pa s)"); ax1.legend(fontsize=8.5, loc="lower left"); panel_label(ax1, "(a)", x=0.9)
ax2.semilogy(log_gd_test, np.abs(mu_cy - y_true_cy) + 1e-12, "-", color="C0", label="error of the Gaussian process")
ax2.semilogy(log_gd_test, np.abs(y_poly_cy - y_true_cy) + 1e-12, "--", color="C3", label="error of the polynomial")
ax2.semilogy(log_gd_test, std_cy, ":", color="k", label="predictive standard deviation")
ax2.set_xlabel(r"$\log_{10}$ shear rate (1/s)"); ax2.set_ylabel("decades"); ax2.set_ylim(1e-7, 3.0); ax2.legend(fontsize=8.5, loc="lower center"); panel_label(ax2, "(b)")
plt.show()
''',
     "(a) Nine points of a Carreau viscosity curve, the posterior mean of a Gaussian process with its band of "
     "two standard deviations, and a cubic polynomial. (b) The errors of the two fits and the predictive "
     "standard deviation of the Gaussian process, which is largest in the gaps between the data."),
]

FIGURES["02"] = [
    ("demo1", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
ell_line = np.logspace(-1.0, 1.0, 41); fit_l, comp_l, lml_l = [], [], []
for lv in ell_line:
    g_l = kernels_gp.GaussianProcessRegressor(length_scale=float(lv), sigma_f=1.0, sigma_n=1e-3, kernel="matern52").fit(x_obs_2, y_obs_2)
    fit_l.append(-0.5 * float(np.dot(y_obs_2, g_l.alpha_))); comp_l.append(-float(np.sum(np.log(np.diag(g_l.L_))))); lml_l.append(g_l.log_marginal_likelihood_)
ax1.semilogx(ell_line, fit_l, "--", label="data-fit term"); ax1.semilogx(ell_line, comp_l, ":", label="complexity term")
ax1.semilogx(ell_line, lml_l, "-", color="k", label="log marginal likelihood")
ax1.set_ylim(-60.0, 60.0); ax1.set_xlabel(r"length-scale $\ell$"); ax1.set_ylabel("value"); ax1.legend(fontsize=9, loc="lower left"); panel_label(ax1, "(a)")
x_f2 = np.linspace(0.0, 4.0, 201)
ax2.plot(x_f2, np.sin(1.6 * x_f2), "k-", lw=1.0, label=r"$\sin(1.6x)$"); ax2.plot(x_obs_2, y_obs_2, "o", ms=4.5, color="0.3", label="data")
for lv, style in [(0.12, ":"), (2.2, "-"), (8.0, "--")]:
    m_l, _ = kernels_gp.GaussianProcessRegressor(length_scale=lv, sigma_f=1.0, sigma_n=1e-3, kernel="matern52").fit(x_obs_2, y_obs_2).predict(x_f2)
    ax2.plot(x_f2, m_l, style, label=rf"$\ell$ = {lv:g}")
ax2.set_xlabel("$x$"); ax2.set_ylabel("posterior mean"); ax2.legend(fontsize=8.5, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=5, columnspacing=0.8, handlelength=1.4); ax2.set_title("(b)", loc="left", fontweight="bold")
plt.show()
''',
     "(a) The two terms of the log marginal likelihood and their sum against the length-scale, for 12 points "
     "of $\\sin(1.6x)$; the constant term is included in the sum. (b) The posterior mean for a length-scale "
     "that is too short, one near the maximum of the marginal likelihood, and one that is too long."),
    ("demo4", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
ax1.plot(ell_candidates, lml_list, "o-"); ax1.set_xlabel(r"length-scale $\ell$"); ax1.set_ylabel("log marginal likelihood"); panel_label(ax1, "(a)")
ax2.semilogy(ell_candidates, rmse_list, "s-", color="C3"); ax2.set_xlabel(r"length-scale $\ell$"); ax2.set_ylabel("RMSE on 100 test points"); panel_label(ax2, "(b)", x=0.9)
plt.show()
''',
     "(a) The log marginal likelihood on the finer grid of length-scales; its maximum is at $\\ell = 2.2$. "
     "(b) The error on test points, which the marginal likelihood does not see; it is smallest at "
     "$\\ell = 3.2$."),
]

FIGURES["03"] = [
    ("demo1", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
d_line = np.linspace(-4.0, 4.0, 401); ell_f = 1.2; k_ff = np.exp(-0.5 * d_line**2 / ell_f**2)
ax1.plot(d_line, k_ff, "-", label=r"$k_{ff}$: value, value"); ax1.plot(d_line, d_line / ell_f**2 * k_ff, "--", label=r"$k_{fd}$: value, slope")
ax1.plot(d_line, (1.0 / ell_f**2 - d_line**2 / ell_f**4) * k_ff, ":", label=r"$k_{dd}$: slope, slope")
ax1.axhline(0.0, color="k", lw=0.8); ax1.set_xlabel("separation $d = x - x'$"); ax1.set_ylabel("covariance"); ax1.legend(fontsize=9, loc="upper right"); panel_label(ax1, "(a)")
x_f3 = np.linspace(0.0, 3.0, 121)
m_a, s_a = kernels_gp.gp_1d_with_derivative_observations(np.array([1.5]), np.array([0.0]), np.array([1.5]), np.array([1.0]), x_f3, length_scale=1.2, sigma_f=1.0, sigma_n=1e-5)
m_b, s_b = kernels_gp.GaussianProcessRegressor(length_scale=1.2, sigma_f=1.0, sigma_n=1e-5, kernel="rbf").fit(np.array([1.5]), np.array([0.0])).predict(x_f3)
ax2.fill_between(x_f3, m_b - 2 * s_b, m_b + 2 * s_b, color="C3", alpha=0.15); ax2.plot(x_f3, m_b, "--", color="C3", label="value only")
ax2.fill_between(x_f3, m_a - 2 * s_a, m_a + 2 * s_a, color="C0", alpha=0.25); ax2.plot(x_f3, m_a, "-", color="C0", label="value and slope")
ax2.plot([1.5], [0.0], "o", color="0.2"); ax2.set_xlabel("$x$"); ax2.set_ylabel("posterior mean ± 2 standard deviations"); ax2.legend(fontsize=9, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2); ax2.set_title("(b)", loc="left", fontweight="bold")
plt.show()
''',
     "(a) The three covariances of the squared-exponential kernel with $\\ell = 1.2$. (b) A Gaussian process "
     "conditioned on one value (zero, at $x = 1.5$), and on that value together with a slope of one at the "
     "same point: the slope tilts the mean and narrows the band near the point."),
    ("demo3", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
ax1.plot(x_grid_3, y_true_3, "k-", lw=1.0, label=r"$\cos x$")
ax1.fill_between(x_grid_3, mu_no_deriv - 2 * std_no_deriv, mu_no_deriv + 2 * std_no_deriv, color="C3", alpha=0.15); ax1.plot(x_grid_3, mu_no_deriv, "--", color="C3", label="two values")
ax1.fill_between(x_grid_3, mu_deriv - 2 * std_deriv, mu_deriv + 2 * std_deriv, color="C0", alpha=0.3); ax1.plot(x_grid_3, mu_deriv, "-", color="C0", label="two values and four slopes")
ax1.plot(xv_3, np.cos(xv_3), "o", color="0.2")
for xd_k in xd_3:
    ax1.plot([xd_k - 0.15, xd_k + 0.15], [np.cos(xd_k) + 0.15 * np.sin(xd_k), np.cos(xd_k) - 0.15 * np.sin(xd_k)], "-", color="k", lw=2.0)
ax1.set_xlabel("$x$"); ax1.set_ylabel("$f(x)$"); ax1.legend(fontsize=9, loc="lower left"); ax1.set_title("(a)", loc="left", fontweight="bold")
ax2.semilogy(x_grid_3, np.abs(mu_no_deriv - y_true_3) + 1e-9, "--", color="C3", label="two values")
ax2.semilogy(x_grid_3, np.abs(mu_deriv - y_true_3) + 1e-9, "-", color="C0", label="two values and four slopes")
ax2.set_xlabel("$x$"); ax2.set_ylabel("absolute error"); ax2.legend(fontsize=9, loc="lower center"); panel_label(ax2, "(b)")
plt.show()
''',
     "(a) Reconstruction of $\\cos x$ from its two end values, and from the end values with four slopes "
     "(short black segments). (b) The errors of the two reconstructions."),
]

FIGURES["04"] = [
    ("demo1", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
ax1.plot(xs_cat, c_exact_fn(xs_cat), "k-", lw=1.0, label="exact profile")
ax1.plot(xs_cat, mu_uncond, "--", color="C3", label="three values")
ax1.plot(xs_cat, mu_bc, "-", color="C0", label="three values and two boundary slopes")
ax1.plot(xv_cat, yv_cat, "o", color="0.2")
ax1.set_xlabel("position $x$ (centre at 0, surface at 1)"); ax1.set_ylabel("concentration $c$"); ax1.legend(fontsize=9, loc="upper left"); panel_label(ax1, "(a)", x=0.9, y=0.12)
ax2.plot(xs_cat, mu_uncond - c_exact_fn(xs_cat), "--", color="C3", label="three values")
ax2.plot(xs_cat, mu_bc - c_exact_fn(xs_cat), "-", color="C0", label="with the two boundary slopes")
ax2.axhline(0.0, color="k", lw=0.8); ax2.set_xlabel("position $x$"); ax2.set_ylabel("prediction minus exact profile"); ax2.legend(fontsize=9, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2); ax2.set_title("(b)", loc="left", fontweight="bold")
plt.show()
''',
     "(a) The concentration profile in a catalyst slab ($\\phi = 2$) reconstructed from three values, without "
     "and with the two boundary conditions on the slope. (b) The errors: without the condition of zero slope "
     "at the centre, the reconstruction is wrong mainly near the centre."),
    ("demo3", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
mu_sf_fig, _ = kernels_gp.GaussianProcessRegressor(length_scale=0.25, sigma_f=1.0, sigma_n=1e-5, kernel="matern52").fit(x_high_4, y_high_obs).predict(x_star_4)
ax1.plot(x_star_4, f_high_fn(x_star_4), "k-", lw=1.0, label="response")
ax1.plot(x_star_4, f_low_fn(x_star_4), ":", color="0.4", label="cheap model")
ax1.plot(x_star_4, mu_sf_fig, "--", color="C3", label="Gaussian process on 4 values")
ax1.plot(x_star_4, mf_res["mu"], "-", color="C0", label="two-level model")
ax1.plot(x_high_4, y_high_obs, "o", color="0.2")
ax1.set_xlabel("$x$"); ax1.set_ylabel("value"); ax1.legend(fontsize=8.5, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2); ax1.set_title("(a)", loc="left", fontweight="bold")
n_list = [3, 4, 6, 8, 12]; e_sf, e_mf = [], []
for n_h in n_list:
    x_h = np.linspace(0.0, 1.0, n_h)
    m_sf, _ = kernels_gp.GaussianProcessRegressor(length_scale=0.25, sigma_f=1.0, sigma_n=1e-5, kernel="matern52").fit(x_h, f_high_fn(x_h)).predict(x_star_4)
    m_mf = kernels_gp.multifidelity_cokriging_1d(x_low_4, y_low_all, x_h, f_high_fn(x_h), f_low_fn(x_h), x_star_4, length_scale_low=0.25, length_scale_delta=0.90, sigma_n=1e-5)["mu"]
    e_sf.append(np.sqrt(np.mean((m_sf - f_high_fn(x_star_4)) ** 2))); e_mf.append(np.sqrt(np.mean((m_mf - f_high_fn(x_star_4)) ** 2)))
ax2.semilogy(n_list, e_sf, "s--", color="C3", label="expensive values alone"); ax2.semilogy(n_list, e_mf, "o-", color="C0", label="two-level model")
ax2.set_xlabel("number of expensive values"); ax2.set_ylabel("RMSE"); ax2.legend(fontsize=9, loc="upper right"); ax2.set_title("(b)", loc="left", fontweight="bold")
plt.show()
''',
     "(a) Two synthetic functions, a response and a cheap model of it, with a Gaussian process fitted to four "
     "values of the response and the two-level model that also uses 35 values of the cheap model. (b) The "
     "error of both against the number of values of the response (recomputed here with equally spaced points "
     "and a length-scale of 0.25 for the single model)."),
]

FIGURES["05"] = [
    ("demo2", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
ax1.fill_between(T_grid, mu_3 - 2 * std_3, mu_3 + 2 * std_3, color="C0", alpha=0.2)
ax1.plot(T_grid, reactor_yield(T_grid), "k-", lw=1.0, label="yield curve (synthetic)"); ax1.plot(T_grid, mu_3, "-", color="C0", label="posterior mean ± 2 std")
ax1.plot(X_init3, y_init3, "o", color="0.2", label="three runs")
ax1.set_xlabel("scaled temperature"); ax1.set_ylabel("yield"); ax1.legend(fontsize=8.5, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2); ax1.set_title("(a)", loc="left", fontweight="bold")
for acq, name, style in [(pi_3, "probability of improvement", ":"), (ei_3, "expected improvement", "-"), (ucb_3, "upper confidence bound", "--")]:
    ax2.plot(T_grid, acq / np.max(acq), style, label=name)
ax2.set_xlabel("scaled temperature"); ax2.set_ylabel("acquisition function / its maximum"); ax2.set_ylim(0.0, 1.5); ax2.legend(fontsize=8.5, loc="upper center", ncol=2); ax2.set_title("(b)", loc="left", fontweight="bold")
plt.show()
''',
     "(a) A synthetic yield curve, three runs, and the Gaussian process fitted to them. (b) The three "
     "acquisition functions, each divided by its maximum: the probability of improvement peaks next to the "
     "best run, and the other two inside the gap between the runs."),
    ("demo4", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
runs_fig = {}
for kap in [0.0, 2.0]:
    X_u = np.array([0.05, 0.25]); y_u = f_multi(X_u)
    for _ in range(8):
        mu_u, std_u = kernels_gp.GaussianProcessRegressor(length_scale=0.18, sigma_f=1.0, sigma_n=1e-5, kernel="matern52").fit(X_u, y_u).predict(T_grid)
        tn = float(T_grid[int(np.argmax(bo_active.ucb_acquisition(mu_u, std_u, kappa=kap)))])
        X_u = np.append(X_u, tn); y_u = np.append(y_u, f_multi(np.array([tn]))[0])
    runs_fig[kap] = (X_u, y_u)
for ax, kap, lab in [(ax1, 0.0, r"(a) $\kappa = 0$"), (ax2, 2.0, r"(b) $\kappa = 2$")]:
    X_u, y_u = runs_fig[kap]
    ax.plot(T_grid, f_multi(T_grid), "k-", lw=1.0, label="yield curve with two peaks (synthetic)")
    ax.plot(X_u[:2], y_u[:2], "s", ms=7, mfc="none", color="0.2", label="two initial runs")
    ax.plot(X_u[2:], y_u[2:], "o", ms=5, color="C3", label="eight runs chosen by the search")
    ax.set_xlabel("scaled temperature"); ax.set_ylabel("yield"); ax.set_ylim(0.0, 1.25); ax.set_title(lab, loc="left", fontsize=10.5)
ax1.legend(fontsize=8.5, loc="upper right")
plt.show()
''',
     "A search with the upper confidence bound on a curve with two peaks. (a) With no weight on the "
     "uncertainty the eight runs stay at the lower peak. (b) With $\\kappa = 2$ they spread over the domain "
     "and find the higher peak."),
]

FIGURES["06"] = [
    ("demo2", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
ax1.fill_between(x_domain, mu_3p - 1.96 * std_3p, mu_3p + 1.96 * std_3p, color="C0", alpha=0.2)
ax1.plot(x_domain, f_lightoff(x_domain), "k-", lw=1.0, label="response (synthetic)"); ax1.plot(x_domain, mu_3p, "-", color="C0", label="posterior mean, 95 % band")
ax1.axhline(tau_target, color="k", ls=":", lw=1.0, label="threshold"); ax1.plot(X_3pt, y_3pt, "o", color="0.2")
ax1.set_xlabel("$x$"); ax1.set_ylabel("response"); ax1.legend(fontsize=8.5, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2); ax1.set_title("(a)", loc="left", fontweight="bold")
ax2.plot(x_domain, 1.96 * std_3p, "--", color="C3", label=r"$1.96\,\sigma_*$ (uncertainty only)")
ax2.plot(x_domain, score_strad, "-", color="C0", label="straddle score")
ax2.axvline(x_next_strad, color="C0", ls=":", lw=1.0)
ax2.set_xlabel("$x$"); ax2.set_ylabel("score"); ax2.legend(fontsize=8.5, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2); ax2.set_title("(b)", loc="left", fontweight="bold")
plt.show()
''',
     "(a) A synthetic response that crosses the threshold 0.5 at $x = 0.62$, three runs, and the Gaussian "
     "process fitted to them. (b) The uncertainty term is the same in the two gaps; the straddle score, "
     "which subtracts the distance of the mean from the threshold, is larger in the right gap (dotted line: "
     "its maximum)."),
    ("demo4", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.0))
gx, gy = np.meshgrid(np.linspace(-0.5, 0.5, 21), np.linspace(-0.5, 0.5, 21)); G2 = np.column_stack([gx.ravel(), gy.ravel()])
f_2d = lambda P: np.tanh(12.0 * (np.sqrt(P[:, 0] ** 2 + P[:, 1] ** 2) - 0.30))          # negative inside a circle of radius 0.30
runs_2d = {}
for use_straddle in (True, False):
    idx = [0, 20, 420, 440, 220]
    for _ in range(12):
        mu_2, sd_2 = kernels_gp.GaussianProcessRegressor(length_scale=0.2, sigma_f=1.0, sigma_n=1e-4, kernel="matern52").fit(G2[idx], f_2d(G2[idx])).predict(G2)
        score_2 = bo_active.straddle_level_set_acquisition(mu_2, sd_2, threshold=0.0, beta=1.96) if use_straddle else sd_2.copy()
        score_2[idx] = -np.inf; idx.append(int(np.argmax(score_2)))
    mu_2, _ = kernels_gp.GaussianProcessRegressor(length_scale=0.2, sigma_f=1.0, sigma_n=1e-4, kernel="matern52").fit(G2[idx], f_2d(G2[idx])).predict(G2)
    runs_2d[use_straddle] = (idx, 100.0 * np.mean(np.sign(mu_2) == np.sign(f_2d(G2))))
th = np.linspace(0.0, 2.0 * np.pi, 200)
for ax, key, lab in [(ax1, True, "(a) straddle design"), (ax2, False, "(b) largest variance")]:
    idx, acc = runs_2d[key]
    ax.plot(0.30 * np.cos(th), 0.30 * np.sin(th), "k-", lw=1.0)
    ax.plot(G2[idx[:5], 0], G2[idx[:5], 1], "s", ms=7, mfc="none", color="0.2"); ax.plot(G2[idx[5:], 0], G2[idx[5:], 1], "o", ms=5, color="C3")
    ax.set_aspect("equal"); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$"); ax.set_title(f"{lab}: {acc:.1f} % of the grid on the correct side", loc="left", fontsize=10)
plt.show()
''',
     "A boundary in two dimensions: a synthetic response that is negative inside the circle. Five initial "
     "runs (squares) and twelve chosen by each design (dots), on a grid of 441 points. The titles give the "
     "share of grid points that the final model assigns to the correct side."),
]

FIGURES["07"] = [
    ("demo2", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
ax1.plot(x_cand, ei_i7, "-", color="C0", label="expected improvement after two runs")
ax1.plot(naive_batch, np.interp(naive_batch, x_cand, ei_i7), "v", ms=8, color="C3", label="its three largest values")
ax1.set_xlabel("$x$"); ax1.set_ylabel("expected improvement"); ax1.legend(fontsize=9, loc="lower center"); panel_label(ax1, "(a)")
X_v, y_v = X_start.copy(), y_start.copy()
for k_w, style in zip(range(3), ["-", "--", ":"]):
    mu_v, std_v = kernels_gp.GaussianProcessRegressor(length_scale=0.25, sigma_f=1.0, sigma_n=1e-5, kernel="matern52").fit(X_v, y_v).predict(x_cand)
    ei_v = bo_active.expected_improvement(mu_v, std_v, y_best=float(np.max(y_v)), xi=0.01); i_b = int(np.argmax(ei_v))
    ax2.plot(x_cand, ei_v, style, label=f"before choosing point {k_w + 1}"); ax2.plot(x_cand[i_b], ei_v[i_b], "o", color="0.2")
    X_v = np.append(X_v, x_cand[i_b]); y_v = np.append(y_v, mu_v[i_b])
ax2.set_xlabel("$x$"); ax2.set_ylabel("expected improvement"); ax2.legend(fontsize=8.5, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, columnspacing=0.8, handlelength=1.4); ax2.set_title("(b)", loc="left", fontweight="bold")
plt.show()
''',
     "(a) The three largest values of the expected improvement are neighbouring grid points. (b) The "
     "Kriging-believer rule: after each choice (dots) the predicted mean is added to the data, the expected "
     "improvement near the chosen point falls to zero, and the next point is chosen elsewhere."),
    ("demo3", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
ax1.plot(x_cand, f_obj(x_cand), "k-", lw=1.0, label="objective (synthetic)")
ax1.axvspan(0.60, 1.0, color="C3", alpha=0.12, label="constraint violated")
ax1.plot(X_cbo[:3], y_cbo[:3], "s", ms=7, mfc="none", color="0.2", label="three initial runs")
for k_r in range(3, len(X_cbo)):
    ax1.plot(X_cbo[k_r], y_cbo[k_r], "o", ms=5, color="C0" if c_cbo[k_r] <= 1e-4 else "C3")
    ax1.annotate(str(k_r - 2), (X_cbo[k_r], y_cbo[k_r]), textcoords="offset points", xytext=(4, -11), fontsize=8)
ax1.set_xlabel("$x$"); ax1.set_ylabel("objective"); ax1.legend(fontsize=9, loc="upper left"); panel_label(ax1, "(a)", x=0.9, y=0.12)
ax2.plot(np.arange(1, 7), c_cbo[3:], "o-"); ax2.axhline(0.0, color="k", ls=":", lw=1.0, label="limit")
ax2.set_xlabel("run of the search"); ax2.set_ylabel("constraint value $c(x)$ of the run"); ax2.legend(fontsize=9, loc="upper left"); panel_label(ax2, "(b)", x=0.9, y=0.12)
plt.show()
''',
     "A search with the constrained expected improvement. (a) The six runs in the order in which they were "
     "chosen; runs in the shaded region violate the constraint. (b) The value of the constraint in each run: "
     "the first and the fifth are infeasible."),
]

FIGURES["08"] = [
    ("demo1", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
z_line = np.linspace(-3.0, 3.0, 301); t_z = np.tanh(z_line); s_z = 1.0 - t_z**2
ax1.plot(z_line, t_z, "-", label=r"$\tanh z$"); ax1.plot(z_line, s_z, "--", label="first derivative")
ax1.plot(z_line, -2.0 * t_z * s_z, ":", label="second derivative"); ax1.plot(z_line, -2.0 * s_z * (1.0 - 3.0 * t_z**2), "-.", label="third derivative")
ax1.axhline(0.0, color="k", lw=0.8); ax1.set_xlabel("$z$"); ax1.set_ylabel("value"); ax1.legend(fontsize=8.5, loc="lower right"); panel_label(ax1, "(a)")
net_f8 = neural_mlp.DifferentiableMLP1D(n_hidden=16, seed=2026); x_f8 = np.linspace(-1.8, 1.8, 241); o_f8 = net_f8.forward_and_derivatives(x_f8)
ax2.plot(x_f8, o_f8["u"], "-", label="$u$"); ax2.plot(x_f8, o_f8["du_dx"], "--", label="$u'$"); ax2.plot(x_f8, o_f8["d2u_dx2"], ":", label="$u''$")
ax2.axhline(0.0, color="k", lw=0.8); ax2.set_xlabel("$x$"); ax2.set_ylabel("network with random weights"); ax2.legend(fontsize=9, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3); ax2.set_title("(b)", loc="left", fontweight="bold")
plt.show()
''',
     "(a) The hyperbolic tangent and its first three derivatives. (b) A network of 16 such units with random "
     "weights, and its first two derivatives with respect to the input, from the closed formulas."),
    ("demo4", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
x_r = np.linspace(-1.8, 1.8, 721); u_r = relu_forward(x_r, w_r, b_r, v_r); o_t = mlp_8.forward_and_derivatives(x_r)
ax1.plot(x_r, np.gradient(np.gradient(u_r, x_r), x_r), "-", color="C3", label="ReLU units")
ax1.plot(x_r, o_t["d2u_dx2"], "-", color="C0", label="tanh units")
ax1.set_xlabel("$x$"); ax1.set_ylabel("second derivative of the network"); ax1.legend(fontsize=9, loc="upper left"); panel_label(ax1, "(a)", x=0.9, y=0.12)
s_list = np.array([0.25, 0.5, 1.0, 2.0, 3.5]); norms = {k: [] for k in ("u", "du_dx", "d2u_dx2", "d3u_dx3")}
for s_w in s_list:
    net_s = neural_mlp.DifferentiableMLP1D(n_hidden=16, seed=2026); net_s.w = net_s.w * s_w
    o_s = net_s.forward_and_derivatives(x_test_8)
    for k in norms: norms[k].append(np.linalg.norm(o_s[k]))
for k, lab, style in [("u", "$u$", "o-"), ("du_dx", "$u'$", "s--"), ("d2u_dx2", "$u''$", "^:"), ("d3u_dx3", "$u^{(3)}$", "d-.")]:
    ax2.loglog(s_list, norms[k], style, ms=4.5, label=lab)
ax2.xaxis.set_minor_formatter(plt.NullFormatter()); ax2.set_xticks([0.25, 0.5, 1.0, 2.0, 3.5]); ax2.set_xticklabels(["0.25", "0.5", "1", "2", "3.5"])
ax2.set_xlabel("scale of the input weights"); ax2.set_ylabel("norm over the test points"); ax2.legend(fontsize=9, loc="upper left"); panel_label(ax2, "(b)", x=0.9, y=0.12)
plt.show()
''',
     "(a) The second derivative of a network with ReLU units, computed by finite differences on a fine grid, "
     "is zero in the range shown, where the network has no kink; that of the network with tanh units is not. "
     "(b) The norms of a tanh network and of its derivatives against the scale of its input weights."),
]

FIGURES["09"] = [
    ("demo1", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
h_line = np.logspace(-8.0, -1.0, 71); x0 = 0.7; e1, e2 = [], []
for h in h_line:
    e1.append(abs((np.sin(x0 + h) - np.sin(x0 - h)) / (2.0 * h) - np.cos(x0)))
    e2.append(abs((np.sin(x0 + h) - 2.0 * np.sin(x0) + np.sin(x0 - h)) / h**2 + np.sin(x0)))
eps_m = np.finfo(float).eps
ax1.loglog(h_line, np.maximum(e1, 1e-17), ".", ms=4, label="measured"); ax1.loglog(h_line, h_line**2 * np.cos(x0) / 6.0, "--", label=r"truncation, $h^2|u^{(3)}|/6$"); ax1.loglog(h_line, eps_m / h_line, ":", label=r"rounding, $\varepsilon/h$")
ax1.set_ylim(1e-14, 1e-1); ax1.set_xlabel("step $h$"); ax1.set_ylabel("error of the first derivative"); ax1.legend(fontsize=8.5, loc="upper center"); ax1.set_title("(a)", loc="left", fontweight="bold")
ax2.loglog(h_line, np.maximum(e2, 1e-17), ".", ms=4, label="measured"); ax2.loglog(h_line, h_line**2 * np.sin(x0) / 12.0, "--", label=r"truncation, $h^2|u^{(4)}|/12$"); ax2.loglog(h_line, 4.0 * eps_m / h_line**2, ":", label=r"rounding, $4\varepsilon/h^2$")
ax2.set_ylim(1e-10, 1e1); ax2.set_xlabel("step $h$"); ax2.set_ylabel("error of the second derivative"); ax2.legend(fontsize=8.5, loc="upper center"); ax2.set_title("(b)", loc="left", fontweight="bold")
plt.show()
''',
     "The error of central differences for $u = \\sin x$ at $x = 0.7$ (an illustration computed here) against "
     "the step, with the two estimates of the text. (a) First derivative: the minimum is near "
     "$h = 10^{-5}$. (b) Second derivative: the minimum is near $h = 10^{-4}$, and the smallest error is "
     "several orders of magnitude larger."),
    ("demo2", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
ax1.plot(x_elm, d2y_target, "k-", lw=1.0, label="exact second derivative"); ax1.plot(x_elm, chk_24["d2u_dx2"], "--", color="C0", label="second derivative of the fit")
ax1.set_xlabel("$x$"); ax1.set_ylabel("second derivative"); ax1.legend(fontsize=9, loc="upper right"); panel_label(ax1, "(a)", x=0.03, y=0.12)
ax2.semilogy(x_elm, np.abs(chk_24["u"] - y_target) + 1e-12, "-", label="function"); ax2.semilogy(x_elm, np.abs(chk_24["du_dx"] - dy_target) + 1e-12, "--", label="first derivative")
ax2.semilogy(x_elm, np.abs(chk_24["d2u_dx2"] - d2y_target) + 1e-12, ":", label="second derivative")
ax2.set_xlabel("$x$"); ax2.set_ylabel("absolute error of the fit"); ax2.legend(fontsize=8.5, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, columnspacing=0.8); ax2.set_ylim(1e-7, 1.0); ax2.set_title("(b)", loc="left", fontweight="bold")
plt.show()
''',
     "A network with 24 fixed random hidden units fitted to 60 values of a function. (a) The second "
     "derivative of the fit and of the function. (b) The errors of the fit and of its first two "
     "derivatives, which are largest near the ends of the interval."),
]

FIGURES["10"] = [
    ("demo2", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
ax1.plot(x_col, u_exact_10, "k-", lw=1.0, label=r"exact, $\cosh(\phi x)/\cosh\phi$"); ax1.plot(x_col[::3], pred_10["u"][::3], "o", ms=4.5, color="C0", label="collocation solution")
ax1.set_xlabel("position $x$ (centre at 0, surface at 1)"); ax1.set_ylabel("concentration $u$"); ax1.legend(fontsize=9, loc="upper left"); panel_label(ax1, "(a)", x=0.9, y=0.12)
ax2.semilogy(x_col, np.abs(pred_10["u"] - u_exact_10) + 1e-16, "-", label="error of the solution")
ax2.semilogy(x_col, np.abs(pred_10["d2u_dx2"] - phi_10**2 * pred_10["u"]) + 1e-16, "--", label="residual of the equation")
ax2.set_xlabel("position $x$"); ax2.set_ylabel("magnitude"); ax2.legend(fontsize=9, loc="lower center"); ax2.set_title("(b)", loc="left", fontweight="bold")
plt.show()
''',
     "(a) The concentration profile in a catalyst slab with $\\phi = 2.5$: collocation with 28 Gaussian basis "
     "functions and the exact solution. (b) The error of the solution and the residual of the differential "
     "equation at the collocation points."),
    ("demo4", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
sig_line = np.linspace(0.03, 0.45, 22); err_s = []
for s_v in sig_line:
    r_s = pinn.solve_linear_bvp_pinn(x_col, centers_10, sigma=float(s_v), q_coeff_fn=lambda x: np.full_like(x, -(phi_10 ** 2)), rhs_fn=lambda x: np.zeros_like(x),
                                     x_bc_left=0.0, bc_left_type="neumann", bc_left_val=0.0, x_bc_right=1.0, bc_right_type="dirichlet", bc_right_val=1.0)
    err_s.append(np.max(np.abs(r_s["predict"](x_col)["u"] - u_exact_10)))
ax1.semilogy(sig_line, err_s, "o-", ms=4); ax1.axvline(1.4 / 27.0, color="k", ls=":", lw=1.0, label="spacing of the centres")
ax1.set_xlabel(r"width $\sigma$ of the basis functions"); ax1.set_ylabel("largest error of the solution"); ax1.legend(fontsize=9, loc="upper right"); panel_label(ax1, "(a)", x=0.9, y=0.55)
n_list = [8, 12, 16, 20, 28, 40]; e_col, e_fd = [], []
for n_b in n_list:
    c_n = np.linspace(-0.2, 1.2, n_b)
    r_n = pinn.solve_linear_bvp_pinn(x_col, c_n, sigma=4.0 * 1.4 / (n_b - 1), q_coeff_fn=lambda x: np.zeros_like(x), rhs_fn=lambda x: -(np.pi ** 2) * np.sin(np.pi * x),
                                     x_bc_left=0.0, bc_left_type="dirichlet", bc_left_val=0.0, x_bc_right=1.0, bc_right_type="dirichlet", bc_right_val=0.0)
    e_col.append(np.max(np.abs(r_n["predict"](x_col)["u"] - np.sin(np.pi * x_col))))
    x_n = np.linspace(0.0, 1.0, n_b); h_n = x_n[1] - x_n[0]; m_n = n_b - 2
    u_n = np.linalg.solve((-2.0 * np.eye(m_n) + np.eye(m_n, k=1) + np.eye(m_n, k=-1)) / h_n**2, -(np.pi ** 2) * np.sin(np.pi * x_n[1:-1]))
    e_fd.append(np.max(np.abs(u_n - np.sin(np.pi * x_n[1:-1]))))
ax2.loglog(n_list, e_fd, "s--", color="C3", label="finite differences"); ax2.loglog(n_list, e_col, "o-", color="C0", label="collocation, width = 4 spacings")
ax2.xaxis.set_minor_formatter(plt.NullFormatter()); ax2.set_xticks([8, 16, 28, 40]); ax2.set_xticklabels(["8", "16", "28", "40"])
ax2.set_xlabel("number of unknowns"); ax2.set_ylabel("largest error"); ax2.legend(fontsize=9, loc="center right"); ax2.set_title("(b)", loc="left", fontweight="bold")
plt.show()
''',
     "(a) The error of the collocation solution of Demonstration 2 against the width of the basis functions. "
     "(b) The error against the number of unknowns for $u'' = -\\pi^2\\sin\\pi x$: second-order finite "
     "differences, and collocation with a width of four spacings of the centres."),
]

FIGURES["11"] = [
    ("demo2", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
x_f11 = np.linspace(0.0, 1.0, 101)
for phi_v, style in [(0.5, "-"), (2.0, "--"), (5.0, ":"), (8.0, "-.")]:
    ax1.plot(x_f11, pinn.solve_hard_bc_thiele_pinn(x_f11, phi=phi_v, n_modes=12)["predict"](x_f11)["u"], style, label=rf"$\phi$ = {phi_v:g}")
ax1.set_xlabel("position $x$ (centre at 0, surface at 1)"); ax1.set_ylabel("concentration $u$"); ax1.legend(fontsize=9, loc="center left"); panel_label(ax1, "(a)", x=0.45)
for phi_v, style in [(0.5, "o-"), (2.0, "s--"), (4.0, "^:")]:
    w_f = pinn.solve_hard_bc_thiele_pinn(x_f11, phi=phi_v, n_modes=10)["weights"]
    ax2.semilogy(np.arange(1, 11), np.abs(w_f) + 1e-18, style, ms=4.5, label=rf"$\phi$ = {phi_v:g}")
ax2.set_xlabel("mode $k$"); ax2.set_ylabel("coefficient $|w_k|$"); ax2.legend(fontsize=9, loc="lower left"); panel_label(ax2, "(b)", x=0.9)
plt.show()
''',
     "(a) Concentration profiles in a catalyst slab for four values of the Thiele modulus, from the trial "
     "function that satisfies both boundary conditions (12 modes). (b) The coefficients of the modes for "
     "three values of $\\phi$ (10 modes): they fall quickly, and more slowly for a steeper profile."),
    ("demo4", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
phi_line = np.logspace(-1.0, 1.0, 25); eta_line = np.array([pinn.solve_hard_bc_thiele_pinn(x_f11, phi=float(p), n_modes=14)["effectiveness_factor"] for p in phi_line])
ax1.loglog(phi_line, np.tanh(phi_line) / phi_line, "k-", lw=1.0, label=r"exact, $\tanh\phi/\phi$"); ax1.loglog(phi_line, eta_line, "o", ms=4.5, color="C0", label="computed")
ax1.loglog(phi_line[phi_line > 1.5], 1.0 / phi_line[phi_line > 1.5], ":", color="C3", label=r"$1/\phi$")
ax1.set_xlabel(r"Thiele modulus $\phi$"); ax1.set_ylabel(r"effectiveness factor $\eta$"); ax1.legend(fontsize=9, loc="lower left"); panel_label(ax1, "(a)", x=0.9)
m_list = [2, 3, 4, 6, 8, 10, 12]
for phi_v, style in [(2.0, "o-"), (8.0, "s--")]:
    e_m = [abs(pinn.solve_hard_bc_thiele_pinn(x_f11, phi=phi_v, n_modes=m)["effectiveness_factor"] - np.tanh(phi_v) / phi_v) + 1e-17 for m in m_list]
    ax2.semilogy(m_list, e_m, style, ms=4.5, label=rf"$\phi$ = {phi_v:g}")
ax2.set_xlabel("number of modes"); ax2.set_ylabel(r"error of $\eta$"); ax2.legend(fontsize=9, loc="lower left"); panel_label(ax2, "(b)", x=0.9)
plt.show()
''',
     "(a) The effectiveness factor against the Thiele modulus, with the exact result and the limit of strong "
     "diffusion limitation. (b) The error of the effectiveness factor against the number of modes, for a "
     "moderate and a large Thiele modulus."),
]

FIGURES["12"] = [
    ("demo1", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
phi_line = np.linspace(1.0, 4.0, 61)
loss_line = pinn.inverse_pinn_thiele_modulus(x_sensors, u_sensors_exact, x_col_12, centers_12, sigma=0.22, phi_grid=phi_line)["losses"]
ax1.semilogy(phi_line, loss_line + 1e-18, "-"); ax1.axvline(phi_true, color="k", ls=":", lw=1.0, label="true value")
ax1.set_xlabel(r"candidate Thiele modulus $\phi$"); ax1.set_ylabel("mean squared misfit at the sensors"); ax1.legend(fontsize=9, loc="lower left"); panel_label(ax1, "(a)", x=0.9)
x_f12 = np.linspace(0.0, 1.0, 101)
for phi_v, style in [(1.5, ":"), (2.35, "-"), (3.5, "--")]:
    ax2.plot(x_f12, np.cosh(phi_v * x_f12) / np.cosh(phi_v), style, label=rf"$\phi$ = {phi_v:g}")
ax2.plot(x_sensors, u_sensors_exact, "o", color="0.2", label="five sensors")
ax2.set_xlabel("position $x$"); ax2.set_ylabel("concentration $u$"); ax2.legend(fontsize=9, loc="upper left"); panel_label(ax2, "(b)", x=0.9, y=0.12)
plt.show()
''',
     "(a) The misfit between the solution of the differential equation and five exact sensor values, against "
     "the candidate value of the Thiele modulus; it has a single minimum, at the true value. (b) The "
     "profiles for three candidates and the sensor values. All profiles pass through 1 at the surface, so a "
     "sensor there would carry no information."),
    ("demo4", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
rng_f12 = np.random.default_rng(12); noise_list = [0.002, 0.005, 0.01, 0.02]; spread = []
for s_v in noise_list:
    est = [pinn.inverse_pinn_thiele_modulus(x_sensors, u_sensors_exact + rng_f12.normal(0.0, s_v, size=5), x_col_12, centers_12, sigma=0.22, phi_grid=np.linspace(1.5, 3.2, 171))["phi_est"] for _ in range(40)]
    spread.append(est)
ax1.boxplot(spread, whis=(5, 95), showfliers=False); ax1.set_xticklabels([f"{s:g}" for s in noise_list])
ax1.axhline(phi_true, color="k", ls=":", lw=1.0); ax1.tick_params(axis="x", which="minor", bottom=False, top=False)
ax1.set_xlabel("standard deviation of the sensor noise"); ax1.set_ylabel(r"estimated $\phi$, 40 realizations"); panel_label(ax1, "(a)")
rel_sd = [100.0 * np.std(1.0 / np.array(e) ** 2) * phi_true**2 for e in spread]
ax2.loglog(noise_list, rel_sd, "o-"); ax2.xaxis.set_minor_formatter(plt.NullFormatter()); ax2.yaxis.set_minor_formatter(plt.NullFormatter()); ax2.set_xticks(noise_list); ax2.set_xticklabels([f"{s:g}" for s in noise_list]); ax2.set_yticks([0.5, 1, 2, 4]); ax2.set_yticklabels(["0.5", "1", "2", "4"]); ax2.set_xlabel("standard deviation of the sensor noise"); ax2.set_ylabel(r"scatter of the estimated $D_{\mathrm{eff}}$ (%)"); panel_label(ax2, "(b)")
print("standard deviation of the estimated D_eff (%):", ", ".join(f"{s:g}: {r:.1f}" for s, r in zip(noise_list, rel_sd)))
plt.show()
''',
     "The estimate under repeated noise (40 realizations at each level, computed here). (a) The estimated "
     "Thiele modulus: boxes show the quartiles and whiskers the 5th and 95th percentiles. (b) The standard "
     "deviation of the estimated effective diffusivity, printed above, grows in proportion to the noise."),
]

FIGURES["13"] = [
    ("demo2", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
t_f13 = np.linspace(0.0, 6.0, 601); c_f13 = np.zeros((601, 2)); c_f13[0] = [1.5, 0.2]
rhs_13 = lambda c: np.array([-0.6 * c[0], 0.6 * c[0] - 0.8 * c[1] ** 2])
for i in range(600):                                   # classical Runge-Kutta steps
    h = t_f13[1] - t_f13[0]; k1 = rhs_13(c_f13[i]); k2 = rhs_13(c_f13[i] + 0.5 * h * k1); k3 = rhs_13(c_f13[i] + 0.5 * h * k2); k4 = rhs_13(c_f13[i] + h * k3)
    c_f13[i + 1] = c_f13[i] + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
ax1.plot(t_f13, c_f13[:, 0], "-", label="$C_A$"); ax1.plot(t_f13, c_f13[:, 1], "--", label="$C_B$")
ax1.set_xlabel("time (s)"); ax1.set_ylabel("concentration (mol/L)"); ax1.legend(fontsize=9, loc="upper right"); panel_label(ax1, "(a)", x=0.45)
lib_f = np.column_stack([np.ones(601), c_f13[:, 0], c_f13[:, 1], c_f13[:, 0] ** 2, c_f13[:, 0] * c_f13[:, 1], c_f13[:, 1] ** 2])
dB = 0.6 * c_f13[:, 0] - 0.8 * c_f13[:, 1] ** 2
xi_ls = np.linalg.lstsq(lib_f, dB + np.random.default_rng(13).normal(0.0, 0.01, 601), rcond=None)[0]
xi_st = sindy_ude.sindy_stlsq(lib_f, dB + np.random.default_rng(13).normal(0.0, 0.01, 601), threshold=0.1)
pos = np.arange(6); ax2.bar(pos - 0.2, xi_ls, 0.4, color="C3", label="least squares"); ax2.bar(pos + 0.2, xi_st, 0.4, color="C0", label="thresholded least squares")
ax2.set_xticks(pos); ax2.set_xticklabels(["1", "$C_A$", "$C_B$", "$C_A^2$", "$C_AC_B$", "$C_B^2$"]); ax2.tick_params(axis="x", which="minor", bottom=False, top=False)
ax2.axhline(0.0, color="k", lw=0.8); ax2.set_ylabel(r"coefficient in $dC_B/dt$"); ax2.legend(fontsize=9, loc="lower left"); panel_label(ax2, "(b)", x=0.45)
print("least squares:", np.round(xi_ls, 3), "| thresholded:", np.round(xi_st, 3))
plt.show()
''',
     "(a) One trajectory of the network $A \\to B$, $2B \\to C$ with $k_1 = 0.6$ and $k_2 = 0.8$ (integrated "
     "here for illustration). (b) The coefficients of the rate of $B$ estimated from this single trajectory "
     "with noise of 0.01 on the derivative, printed above: least squares gives non-zero coefficients to all "
     "six terms, and thresholded least squares keeps the two true ones."),
    ("demo4", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
thr_line = np.logspace(-3.0, 0.3, 34); n_act, p_err = [], []
for thr in thr_line:
    xi_t = sindy_ude.sindy_stlsq(Lib_1d, dC_slightly_noisy, threshold=float(thr))
    n_act.append(int(np.sum(np.abs(xi_t) > 0))); p_err.append(np.max(np.abs(xi_t - xi_true_1d)))
ax1.semilogx(thr_line, n_act, "o-", ms=4); ax1.set_xlabel("threshold"); ax1.set_ylabel("number of terms kept"); panel_label(ax1, "(a)", x=0.9)
ax2.loglog(thr_line, p_err, "o-", ms=4); ax2.axvline(0.45, color="k", ls=":", lw=1.0, label="smallest true coefficient")
ax2.set_xlabel("threshold"); ax2.set_ylabel("largest error of a coefficient"); ax2.legend(fontsize=9, loc="upper left"); panel_label(ax2, "(b)", x=0.9, y=0.12)
plt.show()
''',
     "The choice of the threshold for the rate law $-0.45\\,C - 1.2\\,C^2$ with noise of 0.005 on the "
     "derivative. (a) The number of terms kept. (b) The error of the coefficients: it is small over the range "
     "of thresholds that keep two terms, and jumps when the threshold exceeds the smallest true coefficient."),
]

FIGURES["14"] = [
    ("demo1", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
C_f14 = C_exact_14 + 0.012 * np.random.default_rng(14).normal(0.0, 1.0, size=len(t_grid_14))
ax1.plot(t_grid_14, np.gradient(C_f14, t_grid_14), "-", color="C3", lw=0.7, label="finite differences of the noisy data")
ax1.plot(t_grid_14, dC_exact_14, "k-", lw=1.2, label="exact derivative")
ax1.set_xlabel("time (s)"); ax1.set_ylabel("$dC/dt$ (mol L$^{-1}$ s$^{-1}$)"); ax1.legend(fontsize=9, loc="lower right"); panel_label(ax1, "(a)", x=0.03, y=0.12)
I_f14 = np.concatenate([[0.0], np.cumsum(0.5 * np.diff(t_grid_14) * (C_f14[:-1] ** 2 + C_f14[1:] ** 2))])
ax2.plot(t_grid_14, C_exact_14 - C0_14, "k-", lw=1.2, label="exact $C(t) - C(0)$"); ax2.plot(t_grid_14[::6], -k2_true * I_f14[::6], "o", ms=3.5, color="C0", label=r"$-k_2\int_0^t C^2\,ds$ from the noisy data")
ax2.set_xlabel("time (s)"); ax2.set_ylabel("change of concentration (mol/L)"); ax2.legend(fontsize=9, loc="upper right"); panel_label(ax2, "(b)", x=0.03, y=0.12)
plt.show()
''',
     "A second-order reaction with noise of 0.012 mol/L on the concentration (a realization drawn here). "
     "(a) The derivative by finite differences is dominated by noise. (b) The integral of $C^2$ from the "
     "same data, multiplied by $-k_2$, follows the exact change of concentration."),
    ("demo4", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
noise_line = np.array([0.001, 0.002, 0.005, 0.012, 0.025, 0.04]); rng_f14 = np.random.default_rng(140); e_fd, e_int, n_fd, n_int = [], [], [], []
for s_v in noise_line:
    a, b, c, d = [], [], [], []
    for _ in range(20):
        C_n = C_exact_14 + s_v * rng_f14.normal(0.0, 1.0, size=len(t_grid_14)); Th_n = np.column_stack([np.ones_like(C_n), C_n, C_n**2, C_n**3])
        x_fd = sindy_ude.sindy_stlsq(Th_n, np.gradient(C_n, t_grid_14), threshold=0.15); x_in = sindy_ude.integral_sindy_stlsq(t_grid_14, C_n, Th_n, threshold=0.15)
        a.append(np.linalg.norm(x_fd - xi_true_14)); b.append(np.linalg.norm(x_in - xi_true_14)); c.append(np.sum(np.abs(x_fd) > 0)); d.append(np.sum(np.abs(x_in) > 0))
    e_fd.append(np.median(a)); e_int.append(np.median(b)); n_fd.append(np.mean(c)); n_int.append(np.mean(d))
ax1.loglog(noise_line, e_fd, "s--", color="C3", label="regression on finite differences"); ax1.loglog(noise_line, e_int, "o-", color="C0", label="regression on integrals")
ax1.set_xlabel("standard deviation of the noise (mol/L)"); ax1.set_ylabel("error of the coefficients (median of 20)"); ax1.legend(fontsize=8.5, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=1); ax1.set_title("(a)", loc="left", fontweight="bold")
ax2.semilogx(noise_line, n_fd, "s--", color="C3", label="finite differences"); ax2.semilogx(noise_line, n_int, "o-", color="C0", label="integrals")
print("noise          :", noise_line); print("median error, finite differences:", np.round(e_fd, 4)); print("median error, integrals         :", np.round(e_int, 4)); print("mean number of terms, integrals :", np.round(n_int, 2))
ax2.set_xlabel("standard deviation of the noise (mol/L)"); ax2.set_ylabel("terms kept (mean of 20); the true number is 1"); ax2.set_ylim(0.0, 4.5); ax2.legend(fontsize=8.5, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2); ax2.set_title("(b)", loc="left", fontweight="bold")
plt.show()
''',
     "The two forms of the regression over 20 realizations of the noise at each level (computed here). "
     "(a) The median error of the coefficients, printed above. (b) The mean number of terms kept; the true "
     "number is one. The regression on integrals tolerates more noise than the regression on finite "
     "differences, and also fails at the two highest levels."),
]

FIGURES["15"] = [
    ("demo1", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
C_f15 = np.linspace(0.0, 2.5, 251)
ax1.plot(C_f15, true_lh_rate(C_f15), "k-", lw=1.0, label="rate law (assumed constants)"); ax1.plot(C_train_15, true_lh_rate(C_train_15), "o", ms=4, color="C0", label="25 training values")
for tau_v, style in [(0.5, ":"), (2.0, "--"), (8.0, "-.")]:
    ax1.plot(C_f15, (C_in_demo - C_f15) / tau_v, style, color="C3", label=rf"$(C_{{in}} - C)/\tau$, $\tau$ = {tau_v:g} s")
ax1.set_ylim(0.0, 0.6); ax1.set_xlabel("concentration $C$ (mol/L)"); ax1.set_ylabel("rate (mol L$^{-1}$ s$^{-1}$)"); ax1.legend(fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, columnspacing=0.8); ax1.set_title("(a)", loc="left", fontweight="bold")
ax2.semilogy(C_f15, np.abs(rate_surrogate(C_f15) - true_lh_rate(C_f15)) + 1e-12, "-")
ax2.set_xlabel("concentration $C$ (mol/L)"); ax2.set_ylabel("error of the Gaussian process for the rate"); ax2.set_title("(b)", loc="left", fontweight="bold")
plt.show()
''',
     "(a) The rate law and the supply line $(C_{\\mathrm{in}} - C)/\\tau$ of a stirred tank for three "
     "residence times; the steady state is where they cross. (b) The error of the Gaussian process fitted "
     "to 25 values of the rate."),
    ("demo3", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
tau_line = np.logspace(-2.0, 1.5, 60)
c_true_l = np.array([sindy_ude.solve_hybrid_cstr_steady_state(C_in_test, float(t), true_lh_rate)["C_out"] for t in tau_line])
c_hyb_l = np.array([sindy_ude.solve_hybrid_cstr_steady_state(C_in_test, float(t), rate_surrogate)["C_out"] for t in tau_line])
ax1.semilogx(tau_line, c_true_l, "k-", lw=1.0, label="true"); ax1.semilogx(tau_line[::3], c_hyb_l[::3], "o", ms=4, color="C0", label="hybrid model")
ax1.semilogx(tau_line, np.polyval(bb_poly, tau_line), "--", color="C3", label="polynomial in $\\tau$"); ax1.semilogx(tau_line, bb_gp.predict(tau_line, return_std=False), ":", color="C2", label="Gaussian process in $\\tau$")
ax1.axvspan(0.8, 1.5, color="0.85", label="range of the data")
ax1.set_ylim(-0.5, 2.6); ax1.set_xlabel(r"residence time $\tau$ (s)"); ax1.set_ylabel("outlet concentration (mol/L)"); ax1.legend(fontsize=8.5, loc="lower left"); panel_label(ax1, "(a)", x=0.9)
ax2.loglog(tau_line, np.abs(c_hyb_l - c_true_l) + 1e-12, "-", color="C0", label="hybrid model"); ax2.loglog(tau_line, np.abs(np.polyval(bb_poly, tau_line) - c_true_l) + 1e-12, "--", color="C3", label="polynomial")
ax2.loglog(tau_line, np.abs(bb_gp.predict(tau_line, return_std=False) - c_true_l) + 1e-12, ":", color="C2", label="Gaussian process")
ax2.set_xlabel(r"residence time $\tau$ (s)"); ax2.set_ylabel("absolute error (mol/L)"); ax2.legend(fontsize=8.5, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, columnspacing=0.8); ax2.set_title("(b)", loc="left", fontweight="bold")
plt.show()
''',
     "(a) The outlet concentration of a stirred tank against the residence time: the hybrid model, and two "
     "models fitted directly to ten runs in the shaded range. (b) Their errors. The two direct models are "
     "accurate inside the range of their data only."),
]

FIGURES["16"] = [
    ("demo2", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
cin_line = np.linspace(0.2, 3.0, 57); cs_line = np.array([sindy_ude.solve_hybrid_cstr_steady_state(float(c), tau0, rate_fn_16)["C_out"] for c in cin_line])
sens_line = 1.0 / (1.0 + tau0 * dr_dC_fn_16(cs_line))
ax1.plot(cin_line, cs_line, "-"); ax1.axhline(1.0 / 1.2, color="k", ls=":", lw=1.0, label="maximum of the rate")
ax1.set_xlabel(r"feed concentration $C_{\mathrm{in}}$ (mol/L)"); ax1.set_ylabel("steady state $C^*$ (mol/L)"); ax1.legend(fontsize=9, loc="upper left"); panel_label(ax1, "(a)", x=0.9, y=0.12)
ax2.plot(cin_line, sens_line, "-", label="implicit function theorem"); ax2.plot(cin_line[1:-1:4], np.gradient(cs_line, cin_line)[1:-1:4], "o", ms=4.5, color="C3", label="slope of the curve in (a)")
ax2.axhline(1.0, color="k", ls=":", lw=1.0)
ax2.set_xlabel(r"feed concentration $C_{\mathrm{in}}$ (mol/L)"); ax2.set_ylabel(r"sensitivity $\partial C^*/\partial C_{\mathrm{in}}$"); ax2.legend(fontsize=9, loc="lower right"); panel_label(ax2, "(b)")
plt.show()
''',
     "(a) The steady-state concentration of a stirred tank against the feed concentration, for a residence "
     "time of 1.5 s. (b) Its sensitivity to the feed concentration from the implicit function theorem, and "
     "the numerical slope of the curve in (a). The sensitivity exceeds one where the steady state lies beyond "
     "the maximum of the rate."),
    ("demo3", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
for p_star, style in zip(unseen_phis, ["-", "--", ":", "-."]):
    w_s = np.array([float(g.predict(np.array([p_star]), return_std=False)[0]) for g in branch_gps])
    ax1.plot(x_grid_16, np.cosh(p_star * x_grid_16) / np.cosh(p_star), style, color="k", lw=1.0); ax1.plot(x_grid_16[::5], (1.0 + Trunk_psi @ w_s)[::5], "o", ms=4, label=rf"$\phi$ = {p_star:g}")
ax1.set_xlabel("position $x$"); ax1.set_ylabel("concentration $u$"); ax1.legend(fontsize=9, loc="upper left"); panel_label(ax1, "(a)", x=0.9, y=0.12)
phi_f16 = np.linspace(0.5, 3.5, 61); err_f16 = []
for p_v in phi_f16:
    w_s = np.array([float(g.predict(np.array([p_v]), return_std=False)[0]) for g in branch_gps])
    err_f16.append(np.max(np.abs(1.0 + Trunk_psi @ w_s - np.cosh(p_v * x_grid_16) / np.cosh(p_v))))
ax2.semilogy(phi_f16, err_f16, "-"); ax2.plot(phi_train, np.full_like(phi_train, 2e-6), "|", ms=12, color="k", label="training values")
ax2.set_xlabel(r"Thiele modulus $\phi$"); ax2.set_ylabel("largest error of the predicted profile"); ax2.legend(fontsize=9, loc="lower right"); ax2.set_title("(b)", loc="left", fontweight="bold")
plt.show()
''',
     "A surrogate for the solution as a function of the Thiele modulus. (a) Predicted profiles (dots) and "
     "exact profiles (lines) for four values not used in the fit. (b) The largest error of the predicted "
     "profile over the range of the fit; it is smallest at the nine training values."),
]

FIGURES["17"] = [
    ("demo2", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.0))
cs = ax1.contourf(T_cand, Cu_cand, y_grid_true.reshape(25, 25).T, levels=10, cmap="Greys")
fig.colorbar(cs, ax=ax1, label="yield (synthetic)")
T_runs = X_obs[:, 0] * 50.0 + 515.0; Cu_runs = X_obs[:, 1] * 0.30 + 0.55
ax1.plot(T_runs[:4], Cu_runs[:4], "s", ms=7, mfc="none", color="C0"); ax1.plot(T_runs[4:], Cu_runs[4:], "o", ms=5, color="C3")
for k_r in range(4, len(T_runs)):
    ax1.annotate(str(k_r - 3), (T_runs[k_r], Cu_runs[k_r]), textcoords="offset points", xytext=(4, 3), fontsize=8, color="C3")
ax1.set_xlabel("temperature (K)"); ax1.set_ylabel("copper fraction"); ax1.set_title("(a)", loc="left", fontweight="bold")
ax2.plot(np.arange(1, len(y_obs) + 1), 100.0 * np.maximum.accumulate(y_obs) / y_global_max, "o-")
ax2.axvline(4.5, color="k", ls=":", lw=1.0); ax2.set_xlabel("run (the first four are the corners)"); ax2.set_ylabel("best yield so far (% of the maximum)"); ax2.set_title("(b)", loc="left", fontweight="bold")
plt.show()
''',
     "(a) The synthetic yield surface, the four corner runs (squares) and the ten runs chosen by the expected "
     "improvement, numbered in order. (b) The best yield found against the number of runs."),
    ("demo3", r'''
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
ax1.hist(100.0 * np.array(rand_bests) / y_global_max, bins=12, color="0.7", edgecolor="0.4", label="14 random runs, 50 repetitions")
ax1.axvline(100.0 * best_factorial_16 / y_global_max, color="C3", ls="--", label="grid of 16 runs"); ax1.axvline(100.0 * best_sdl_14 / y_global_max, color="C0", ls="-", label="sequential search, 14 runs")
ax1.set_xlabel("best yield found (% of the maximum)"); ax1.set_ylabel("count"); ax1.set_ylim(0.0, 14.5); ax1.legend(fontsize=8.5, loc="upper left"); ax1.set_title("(a)", loc="left", fontweight="bold")
res_test = y_grid_true[test_ids] - mu_test
ax2.hist(res_test, bins=40, color="0.7", edgecolor="0.4"); ax2.axvline(-cp_17["q_hat"], color="C3", ls="--"); ax2.axvline(cp_17["q_hat"], color="C3", ls="--", label="conformal interval, target 90 %")
ax2.set_xlabel("true yield minus prediction, 525 test points"); ax2.set_ylabel("count"); ax2.legend(fontsize=8.5, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2); ax2.set_title("(b)", loc="left", fontweight="bold")
plt.show()
''',
     "(a) The best yield found by 14 random runs in 50 repetitions, by an evenly spaced grid of 16 runs, and "
     "by the sequential search. (b) The errors of the final model on the 525 test points and the conformal "
     "interval, which contains 86.5 % of them."),
]
