"""
Regenerates Figure 14 (dwell-time-guard ablation, Section VII-H). Runs
ATAU-SP with dwell_guard True/False at the nominal operating point and
plots the resulting TAU-count and total-cost difference.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sim_core import CELLS, NEIGHBORS, partition_tracking_areas, seed_from
from sim_schemes import (build_population, simulate_population_crossings, Order1Markov,
                          Order2Markov, run_scheme_for_ue, CU_CP_DEFAULT)

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "figures")
plt.rcParams.update({"figure.dpi": 150, "font.size": 11})


def run_guard(guard, n_ue=100, n_reps=15, cmr_nominal=1.0, ta_size=18, scheme="atau_sp"):
    ta_assign = partition_tracking_areas(CELLS, NEIGHBORS, ta_size)
    tau_tot = pp_tot = paged_tot = 0
    for rep in range(n_reps):
        rng = np.random.default_rng(seed_from("guard", rep, guard))
        cmr, lam_m, lam_c = build_population(rng, n_ue, cmr_nominal, 0.6, 10.0, "RWP")
        cell_seqs, cross_times = simulate_population_crossings(rng, n_ue, lam_m, "RWP")
        call_times = [np.cumsum(rng.exponential(1.0 / max(lc, 1e-6), size=max(20, int(lc * 1200 * 1.5) + 10))) for lc in lam_c]
        call_times = [ct[ct <= 1200.0] for ct in call_times]
        m1 = Order1Markov(); m2 = Order2Markov()
        for i in range(n_ue):
            res = run_scheme_for_ue(scheme, cell_seqs[i], cross_times[i], call_times[i], cmr[i],
                                     ta_assign, m1, m2, d_max=3, dwell_guard=guard,
                                     cu=CU_CP_DEFAULT, cp=1.0)
            tau_tot += res["n_tau"]; pp_tot += res["pingpong_suppressed"]; paged_tot += res["cells_paged"]
    return tau_tot / n_reps, pp_tot / n_reps, paged_tot / n_reps


if __name__ == "__main__":
    stats = {}
    for guard in [True, False]:
        tau, pp, paged = run_guard(guard)
        stats[guard] = (tau, paged)
        print(f"guard={guard}: TAU/rep={tau:.1f} pingpong/rep={pp:.1f} paged/rep={paged:.1f} "
              f"cost={10.0*tau+paged:.1f}")

    labels = ["With dwell-time\nguard", "Without dwell-time\nguard"]
    tau_vals = [stats[True][0], stats[False][0]]
    cost_vals = [10.0 * stats[True][0] + stats[True][1], 10.0 * stats[False][0] + stats[False][1]]

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    axes[0].bar(labels, tau_vals, color=["#1f4e8c", "#c0392b"])
    axes[0].set_ylabel("Mean TAU count / replication"); axes[0].set_title("TAU rate")
    for i, v in enumerate(tau_vals):
        axes[0].text(i, v + 10, f"{v:.0f}", ha="center")
    axes[1].bar(labels, cost_vals, color=["#1f4e8c", "#c0392b"])
    axes[1].set_ylabel("Total signaling cost"); axes[1].set_title("Total cost")
    for i, v in enumerate(cost_vals):
        axes[1].text(i, v + 200, f"{v:.0f}", ha="center")
    fig.suptitle("Dwell-time-guard ablation (ATAU-SP, CMR = 1, ~18 cells/TA)")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_dwell_guard_ablation.png")); plt.close()
    print("saved fig_dwell_guard_ablation.png")
