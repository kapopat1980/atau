"""
Regenerates Figure 13 (D_max delay-cost trade-off with entropy lower
bound, Sections V-B and VII-G). Sweeps D_max, records simulated mean
paging delay and total cost, and overlays the analytical entropy bound
computed separately (see the printed values for the entropy/candidate-set
computation reproduced from the paper).
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sim_core import CELLS, NEIGHBORS, partition_tracking_areas, ring_cells, seed_from
from sim_schemes import (build_population, simulate_population_crossings, Order1Markov,
                          Order2Markov, run_scheme_for_ue, optimal_K, CU_CP_DEFAULT)

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "figures")
plt.rcParams.update({"figure.dpi": 150, "font.size": 11})


def run_dmax(dmax, n_ue=100, n_reps=15, cmr_nominal=1.0, ta_size=18, scheme="atau_sp"):
    ta_assign = partition_tracking_areas(CELLS, NEIGHBORS, ta_size)
    tau_tot = paged_tot = 0
    all_delays = []
    for rep in range(n_reps):
        rng = np.random.default_rng(seed_from("dmax", rep, dmax))
        cmr, lam_m, lam_c = build_population(rng, n_ue, cmr_nominal, 0.6, 10.0, "RWP")
        cell_seqs, cross_times = simulate_population_crossings(rng, n_ue, lam_m, "RWP")
        call_times = [np.cumsum(rng.exponential(1.0 / max(lc, 1e-6), size=max(20, int(lc * 1200 * 1.5) + 10))) for lc in lam_c]
        call_times = [ct[ct <= 1200.0] for ct in call_times]
        m1 = Order1Markov(); m2 = Order2Markov()
        for i in range(n_ue):
            res = run_scheme_for_ue(scheme, cell_seqs[i], cross_times[i], call_times[i], cmr[i],
                                     ta_assign, m1, m2, d_max=dmax, dwell_guard=True,
                                     cu=CU_CP_DEFAULT, cp=1.0, track_delay=True)
            tau_tot += res["n_tau"]; paged_tot += res["cells_paged"]
            if not np.isnan(res["mean_delay"]):
                all_delays.append(res["mean_delay"])
    cost = 10.0 * tau_tot / n_reps + paged_tot / n_reps
    return np.mean(all_delays), cost


def entropy_bound(n_ue=100, cmr_nominal=1.0, ta_size=18, d_max=3):
    """Reproduces the entropy computation reported in Section V-B."""
    ta_assign = partition_tracking_areas(CELLS, NEIGHBORS, ta_size)
    rng = np.random.default_rng(99)
    cmr, lam_m, lam_c = build_population(rng, n_ue, cmr_nominal, 0.6, 10.0, "RWP")
    cell_seqs, cross_times = simulate_population_crossings(rng, n_ue, lam_m, "RWP")
    m1 = Order1Markov()
    for i in range(n_ue):
        seq = cell_seqs[i]
        n = min(40, len(seq) - 1)
        for a, b in zip(seq[:n], seq[1:n + 1]):
            m1.observe(a, b)
    entropies, cand_sizes = [], []
    for i in range(n_ue):
        K = optimal_K(cmr[i])
        idx = min(45, len(cell_seqs[i]) - 1)
        cell = int(cell_seqs[i][idx])
        cands = list(ring_cells(cell, max(K, 1)))
        dist = m1.dist_from(cell, 2, cands)
        p = np.array(list(dist.values())); p = p[p > 0]
        entropies.append(-np.sum(p * np.log2(p)))
        cand_sizes.append(len(cands))
    H = np.mean(entropies); avg_n = np.mean(cand_sizes)
    bound = H / np.log2(max(avg_n / d_max, 1.01))
    return H, avg_n, bound


if __name__ == "__main__":
    dmax_list = [1, 2, 3, 4, 5]
    delays, costs = [], []
    for d in dmax_list:
        delay, cost = run_dmax(d)
        delays.append(delay); costs.append(cost)
        print(f"D_max={d}: mean_delay={delay:.3f} rounds, cost={cost:.1f}")

    H, avg_n, bound = entropy_bound(d_max=3)
    print(f"Entropy H(pi)={H:.2f} bits, mean |candidates|={avg_n:.1f}, "
          f"entropy lower bound at D_max=3: {bound:.2f} rounds")

    fig, ax1 = plt.subplots(figsize=(7, 5))
    ax1.plot(dmax_list, delays, "o-", color="#c0392b", label="Simulated mean delay")
    ax1.axhline(bound, color="#7f7f7f", linestyle="--", label=f"Entropy lower bound at D_max=3 (~{bound:.2f} rounds)")
    ax1.set_xlabel("Paging delay bound D_max (rounds)")
    ax1.set_ylabel("Mean paging delay (rounds)", color="#c0392b")
    ax1.tick_params(axis="y", labelcolor="#c0392b")
    ax2 = ax1.twinx()
    ax2.plot(dmax_list, costs, "s--", color="#1f4e8c", label="Total signaling cost")
    ax2.set_ylabel("Total signaling cost", color="#1f4e8c")
    ax2.tick_params(axis="y", labelcolor="#1f4e8c")
    ax1.set_title("Delay-cost trade-off vs. D_max, with entropy-based lower bound\n(ATAU-SP, CMR = 1, ~18 cells/TA)")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="center right")
    ax1.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig12_dmax_entropy.png")); plt.close()
    print("saved fig12_dmax_entropy.png")
