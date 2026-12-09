"""Reconstruct the centered L1 manufactured-solution example in Section 4."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_banded
from scipy.special import gamma

ROOT = Path(__file__).resolve().parent


def order(m, p):
    return p["alpha_min"] + (p["alpha_max"] - p["alpha_min"]) / (
        1 + np.maximum(0, m) / p["critical_deposition"]
    )


def history_weights(t, alpha):
    # Rows correspond to spatial nodes, columns to time intervals.
    power = 1 - alpha[:, None]
    lag = t[-1] - t
    widths = np.diff(t)
    integrals = np.empty((len(alpha), len(widths)))
    # expm1 avoids cancellation for short intervals far back in time.
    integrals[:, :-1] = -lag[:-2]**power * np.expm1(
        power * np.log1p(-widths[:-1] / lag[:-2])
    )
    integrals[:, -1] = widths[-1]**power[:, 0]
    return integrals / (gamma(1 + power) * widths)


def run(p):
    j, nsteps = p["space_intervals"], p["time_steps"]
    x = np.linspace(0, 1, j + 1)
    t = p["final_time"] * np.linspace(0, 1, nsteps + 1)**p["grading"]
    wave = np.sin(np.pi * x)
    wave[[0, -1]] = 0
    sigma, k, d = p["sigma"], p["deposition_rate"], p["diffusivity"]
    exact_u = (1 + t[:, None]**sigma) * wave
    exact_m = k * (t + t**(1 + sigma) / (1 + sigma))[:, None] * wave
    u, m = np.zeros_like(exact_u), np.zeros_like(exact_m)
    u[0] = wave
    coupling = d * j**2
    matrix = np.zeros((3, j - 1))
    matrix[0, 1:] = matrix[2, :-1] = -coupling
    for n in range(1, len(t)):
        now = t[n]
        previous = u[n-1, 1:-1]
        exact_order = order(exact_m[n, 1:-1], p)
        source = (wave[1:-1] * gamma(1 + sigma) * now**(sigma - exact_order)
                  / gamma(1 + sigma - exact_order)
                  + (d * np.pi**2 + k) * exact_u[n, 1:-1])
        increments = np.diff(u[:n, 1:-1], axis=0).T
        half_step = k * (now - t[n-1]) / 2
        trial = previous.copy()
        for _ in range(60):
            deposit = m[n-1, 1:-1] + half_step * (previous + trial)
            weights = history_weights(t[:n+1], order(deposit, p))
            last = weights[:, -1]
            history = (weights[:, :-1] * increments).sum(axis=1)
            matrix[1] = last + k + 2 * coupling
            updated = solve_banded((1, 1), matrix, source + last * previous - history)
            if np.max(np.abs(updated - trial)) < 1e-13:
                break
            trial = updated
        else:
            raise RuntimeError(f"Picard iteration failed at step {n}")
        u[n, 1:-1] = updated
        m[n, 1:-1] = m[n-1, 1:-1] + half_step * (previous + updated)

    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    grid_t, grid_x = np.meshgrid(t, x, indexing="ij")
    columns = [grid_t, grid_x, u, exact_u, m, exact_m, order(m, p)]
    np.savetxt(out / "solution.csv", np.column_stack([a.ravel() for a in columns]),
               delimiter=",", header="t,x,u,u_exact,m,m_exact,alpha", comments="")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    for ax, numerical, exact, label in zip(axes, (u, m), (exact_u, exact_m),
                                            ("Concentration u", "Deposition m")):
        ax.plot(x, exact[-1], label="Exact")
        ax.plot(x[::4], numerical[-1, ::4], "o", ms=3, label="Centered L1")
        ax.set(xlabel="Position x", ylabel=label, title=f"t = {t[-1]:g}")
        ax.legend()
    fig.savefig(out / "profiles.png", dpi=160)
    plt.close(fig)
    print(f"Maximum nodal errors: Eu={np.max(abs(u-exact_u)):.7g}, "
          f"Em={np.max(abs(m-exact_m)):.7g}")


if __name__ == "__main__":
    run(json.loads((ROOT / "parameters.json").read_text()))
