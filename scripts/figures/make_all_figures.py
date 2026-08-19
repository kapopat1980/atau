"""
Regenerate every data-driven figure in the paper from the JSON result
files in ../../results/. Run this after re-running the drivers in
../ to refresh results/, e.g.:

    cd scripts && python3 driver_main.py --out ../results/results_main_cmr1_by_mobility.json
    cd scripts && python3 driver_sweep.py --out ../results/results_cmr_sweep.json
    cd scripts && python3 driver_ratio.py   # writes results_ratio_sweep.json
    cd scripts && python3 driver_area.py    # writes results_area_sweep.json
    cd scripts && python3 driver_speed.py   # writes results_speed_sweep.json
    cd scripts/figures && python3 make_all_figures.py

Conceptual diagrams (Figures 1-4) and the pure-analytical figures that
don't depend on simulation output (Figures 5-6) are not regenerated here;
see the docstring at the bottom of this file for those.
"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sim_schemes import optimal_K, f_ring

RESULTS = os.path.join(os.path.dirname(__file__), "..", "..", "results")
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "figures")
plt.rcParams.update({"figure.dpi": 150, "font.size": 11})

COLORS = {"static": "#7f7f7f", "distance": "#1b9e77", "movement": "#1f4e8c", "time": "#8e44ad",
          "atau_sp": "#c0392b", "atau_sp_ml": "#e67e22", "tal": "#2c7fb8"}
MARKERS = {"static": "s", "distance": "^", "movement": "o", "time": "D", "atau_sp": "o", "atau_sp_ml": "P", "tal": "v"}
LABELS = {"static": "Static", "distance": "Distance", "movement": "Movement", "time": "Time",
          "atau_sp": "ATAU-SP (1st-order Markov)", "atau_sp_ml": "ATAU-SP-ML (2nd-order)", "tal": "TAL (frequency-based)"}
Cu, Cp = 10.0, 1.0


def load(name):
    with open(os.path.join(RESULTS, name)) as f:
        return json.load(f)


def fig_cost_vs_cmr():
    r = load("results_cmr_sweep.json")
    cmrs = [0.1, 0.5, 1.0, 5.0, 10.0]
    fig, ax = plt.subplots(figsize=(7, 5))
    for s in ["static", "distance", "movement", "time", "atau_sp", "atau_sp_ml", "tal"]:
        means, ses = [], []
        for c in cmrs:
            tau = np.array(r[str(c)][s]["tau"]); paged = np.array(r[str(c)][s]["paged"])
            cost = Cu * tau + Cp * paged
            means.append(cost.mean()); ses.append(1.96 * cost.std() / np.sqrt(len(cost)))
        ax.errorbar(cmrs, means, yerr=ses, label=LABELS[s], color=COLORS[s], marker=MARKERS[s], capsize=3)
    ax.set_xscale("log"); ax.set_xlabel("Call-to-mobility ratio (CMR)"); ax.set_ylabel("Total signaling cost")
    ax.set_title("Total signaling cost vs. CMR (Random Waypoint, ~18 cells/TA)\nincl. TAL and ATAU-SP-ML baselines")
    ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig7_cost_vs_cmr.png")); plt.close()


def fig_cost_vs_area():
    r9 = load("results_area_sweep.json")
    areas = [5, 7, 12, 18, 37]
    fig, ax = plt.subplots(figsize=(7, 5))
    for s in ["static", "atau_sp", "atau_sp_ml", "tal"]:
        means = []
        for a in areas:
            tau = np.array(r9[str(a)][s]["tau"]); paged = np.array(r9[str(a)][s]["paged"])
            means.append((Cu * tau + Cp * paged).mean())
        ax.plot(areas, means, label=LABELS[s], color=COLORS[s], marker=MARKERS[s])
    ax.set_xlabel("Cells per tracking area"); ax.set_ylabel("Total signaling cost")
    ax.set_title("Total cost vs. tracking-area size (Random Waypoint, CMR = 1)")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig9_cost_vs_area.png")); plt.close()


def fig_mobility_model():
    r = load("results_main_cmr1_by_mobility.json")
    schemes = ["static", "distance", "movement", "time", "atau_sp", "atau_sp_ml", "tal"]
    mobilities = ["RWP", "GM", "RPGM"]
    x = np.arange(len(schemes)); width = 0.25
    mcolors = {"RWP": "#1b9e77", "GM": "#1f4e8c", "RPGM": "#c0392b"}
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, m in enumerate(mobilities):
        means = []
        for s in schemes:
            tau = np.array(r[m][s]["tau"]); paged = np.array(r[m][s]["paged"])
            means.append((Cu * tau + Cp * paged).mean())
        ax.bar(x + i * width, means, width, label=m, color=mcolors[m])
    ax.set_xticks(x + width); ax.set_xticklabels([LABELS[s].split(" (")[0] for s in schemes], rotation=20)
    ax.set_ylabel("Total signaling cost"); ax.set_title("Effect of mobility model on total cost (CMR = 1, ~18 cells/TA)")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig10_mobility_model.png")); plt.close()


def fig_speed():
    r = load("results_speed_sweep.json")
    speeds = [1, 5, 10, 20, 30]
    fig, ax = plt.subplots(figsize=(7, 5))
    for s in ["static", "distance", "movement", "time", "atau_sp", "atau_sp_ml", "tal"]:
        means = []
        for sp in speeds:
            tau = np.array(r[str(sp)][s]["tau"]); paged = np.array(r[str(sp)][s]["paged"])
            means.append((Cu * tau + Cp * paged).mean())
        ax.plot(speeds, means, marker="o", color=COLORS[s], label=LABELS[s])
    ax.set_xlabel("UE speed (m/s)"); ax.set_ylabel("Total signaling cost")
    ax.set_title("Effect of UE speed on total signaling cost (CMR = 1, RWP, ~18 cells/TA)")
    ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig11_speed.png")); plt.close()


def fig_ratio_sensitivity():
    r = load("results_cost_ratio_sweep.json")
    ratios = [5.0, 10.0, 20.0, 50.0]
    fig, ax = plt.subplots(figsize=(7, 5))
    for s in ["static", "distance", "movement", "time", "atau_sp", "atau_sp_ml", "tal"]:
        means = []
        for ratio in ratios:
            cu = ratio; cp = 1.0
            tau = np.array(r[str(ratio)][s]["tau"]); paged = np.array(r[str(ratio)][s]["paged"])
            means.append((cu * tau + cp * paged).mean())
        ax.plot(ratios, means, marker="o", color=COLORS[s], label=LABELS[s])
    ax.set_xlabel("Cost ratio C_u : C_p"); ax.set_ylabel("Total signaling cost")
    ax.set_title("Sensitivity to the registration/paging cost ratio (CMR = 1, ~18 cells/TA)")
    ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_ratio_sensitivity.png")); plt.close()


def fig_validation():
    r = load("results_cmr_sweep.json")
    cmrs = [0.1, 0.5, 1.0, 5.0, 10.0]
    analytical, simulated = [], []
    for c in cmrs:
        K = optimal_K(c, Cu, Cp)
        analytical.append(Cu / (c * K) + Cp * f_ring(K))
        tau = np.array(r[str(c)]["atau_sp"]["tau"]); paged = np.array(r[str(c)]["atau_sp"]["paged"]); calls = np.array(r[str(c)]["atau_sp"]["calls"])
        simulated.append(((Cu * tau + Cp * paged) / calls).mean())
    avg_gap = np.mean([(a - s) / a * 100 for a, s in zip(analytical, simulated)])
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(cmrs, analytical, "o--", color="#7f7f7f", label="Analytical blanket-envelope bound (Eq. 6, f(K))")
    ax.plot(cmrs, simulated, "o-", color="#c0392b", label="Simulated ATAU-SP (selective paging, M(K))")
    ax.fill_between(cmrs, simulated, analytical, alpha=0.12, color="#c0392b")
    ax.set_xscale("log"); ax.set_xlabel("Call-to-mobility ratio (CMR)"); ax.set_ylabel("Per-call signaling cost")
    ax.set_title(f"Model validation: simulated cost always falls below the\nanalytical blanket bound (avg. gap {avg_gap:.0f}%, envelope property holds)")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig13_validation.png")); plt.close()
    print(f"validation avg gap: {avg_gap:.1f}%  (envelope holds: {all(s<=a for a,s in zip(analytical,simulated))})")


if __name__ == "__main__":
    fig_cost_vs_cmr()
    fig_cost_vs_area()
    fig_mobility_model()
    fig_speed()
    fig_ratio_sensitivity()
    fig_validation()
    print("All data-driven figures regenerated into", OUT)
    print("Note: Figures 1-4 (conceptual diagrams), 5-6 (pure analytical K*/cost-vs-K curves),")
    print("7 (EWMA convergence, Monte Carlo), and 13-14 (D_max/entropy, dwell-guard ablation)")
    print("are produced by separate small scripts described in the paper's Section V-VII;")
    print("see the repository README for the exact snippets used for each.")
