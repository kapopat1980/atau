"""
Regenerates Figure 7 (EWMA-CMR convergence, Section V-A). Self-contained:
runs a synthetic Monte Carlo test rather than reading from results/, since
this analysis characterizes the estimator itself, not the DES output.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "figures")
plt.rcParams.update({"figure.dpi": 150, "font.size": 11})
rng = np.random.default_rng(42)


def ewma_test(true_cmr, alpha, n_events=150, n_trials=300, cold_start_factor=5.0):
    errs = np.zeros(n_events)
    for _ in range(n_trials):
        lam_m, lam_c = 1.0, true_cmr
        m_est, c_est = cold_start_factor / lam_m, 1.0 / (lam_c * cold_start_factor)
        m_gaps = rng.exponential(1.0 / lam_m, n_events)
        c_gaps = rng.exponential(1.0 / lam_c, n_events)
        for n in range(n_events):
            m_est = alpha * m_gaps[n] + (1 - alpha) * m_est
            c_est = alpha * c_gaps[n] + (1 - alpha) * c_est
            cmr_est = m_est / c_est
            errs[n] += abs(cmr_est - true_cmr) / true_cmr
    return errs / n_trials


if __name__ == "__main__":
    fig, ax = plt.subplots(figsize=(7, 5))
    for alpha, color in zip([0.05, 0.1, 0.2], ["#1f4e8c", "#c0392b", "#1b9e77"]):
        errs = ewma_test(1.0, alpha)
        ax.plot(np.arange(1, len(errs) + 1), errs * 100, color=color, label=f"alpha = {alpha}")
        floor = np.sqrt(alpha / (2 - alpha)) * 100
        ax.axhline(floor, color=color, linestyle=":", alpha=0.5)
    ax.set_xlabel("Observed crossing/call events since cold start")
    ax.set_ylabel("Mean relative CMR estimation error (%)")
    ax.set_title("EWMA-CMR convergence: bias decay from a 5x-mismatched\ncold start toward the steady-state noise floor (dotted)")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_ewma_convergence.png")); plt.close()
    print("saved fig_ewma_convergence.png")
