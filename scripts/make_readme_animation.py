"""Animation at the top of README.md: a sequential search with the expected improvement.

Left: a synthetic yield curve with two peaks, the runs made so far, and the Gaussian process
fitted to them. Right: the expected improvement, whose maximum is the next run.

Run from the repository root:  python scripts/make_readme_animation.py
Output: docs/images/bayesian_optimization.gif
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, root)

from engml_3_frontier import bo_active, kernels_gp  # noqa: E402
from engml_3_frontier.plotting import use_style  # noqa: E402


def yield_curve(t):
    """A synthetic yield against a scaled temperature, with a lower peak near 0.08 (Lecture 5)."""
    return 0.50 * np.exp(-60.0 * (t - 0.08) ** 2) + np.exp(-2.0 * (t - 0.628) ** 2) * np.sin(np.pi * t)


use_style()
grid = np.linspace(0.05, 0.95, 200)
x_runs = np.array([0.05, 0.25])
y_runs = yield_curve(x_runs)
frames = []
for step in range(9):
    gp = kernels_gp.GaussianProcessRegressor(length_scale=0.18, sigma_f=1.0, sigma_n=1e-5, kernel="matern52").fit(x_runs, y_runs)
    mean, std = gp.predict(grid)
    ei = bo_active.expected_improvement(mean, std, y_best=float(np.max(y_runs)), xi=0.01)
    x_next = float(grid[int(np.argmax(ei))])
    frames.append((x_runs.copy(), y_runs.copy(), mean, std, ei, x_next))
    x_runs = np.append(x_runs, x_next)
    y_runs = np.append(y_runs, yield_curve(np.array([x_next]))[0])
best = float(np.max(frames[-1][1]))
print(f"best yield after {len(frames[-1][0])} runs: {best:.4f}; maximum of the curve on the grid: {np.max(yield_curve(grid)):.4f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.0))
ax1.set_xlim(0.0, 1.0); ax1.set_ylim(-0.6, 1.8); ax1.set_xlabel("scaled temperature"); ax1.set_ylabel("yield (synthetic)")
ax2.set_xlim(0.0, 1.0); ax2.set_ylim(0.0, 1.25); ax2.set_xlabel("scaled temperature"); ax2.set_ylabel("expected improvement / its maximum")
ax1.set_title("runs so far and the Gaussian process", fontsize=10.5); ax2.set_title("where to run next", fontsize=10.5)
ax1.plot(grid, yield_curve(grid), "k-", lw=1.0, label="yield curve, unknown to the search")
line_mean, = ax1.plot([], [], "-", color="C0", label="posterior mean ± 2 standard deviations")
runs, = ax1.plot([], [], "o", color="0.2", label="runs")
line_ei, = ax2.plot([], [], "-", color="C3")
marker_next = ax2.axvline(0.5, color="k", ls=":", lw=1.0)
text = ax2.text(0.04, 0.93, "", transform=ax2.transAxes, fontsize=10)
ax1.legend(fontsize=8.5, loc="upper right")
band = [None]
n_hold = 3


def update(frame):
    k = min(frame // n_hold, len(frames) - 1)
    x_r, y_r, mean, std, ei, x_next = frames[k]
    if band[0] is not None:
        band[0].remove()
    band[0] = ax1.fill_between(grid, mean - 2.0 * std, mean + 2.0 * std, color="C0", alpha=0.2)
    line_mean.set_data(grid, mean); runs.set_data(x_r, y_r)
    line_ei.set_data(grid, ei / max(float(np.max(ei)), 1e-300)); marker_next.set_xdata([x_next, x_next])
    text.set_text(f"{len(x_r)} runs made; best yield {np.max(y_r):.3f}")
    return []


anim = FuncAnimation(fig, update, frames=n_hold * len(frames) + 4, interval=400)
out = os.path.join(root, "docs", "images", "bayesian_optimization.gif")
anim.save(out, writer=PillowWriter(fps=2.5), dpi=88)
print("wrote", os.path.normpath(out))
