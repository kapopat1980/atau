"""Regenerates Figures 5-6 (pure analytical cost-vs-K and K*-vs-CMR curves,
Section V). No simulation involved -- purely Eq. (6)-(7) evaluated
numerically with the calibrated constant kappa=0.93."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sim_schemes import f_ring, optimal_K

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "figures")
plt.rcParams.update({"figure.dpi": 150, "font.size": 11})

Cu, Cp = 20.0, 1.0
Ks = np.arange(1, 13)
fig, ax = plt.subplots(figsize=(7, 5))
for cmr, color in zip([0.2, 0.5, 1, 2, 5], ["#7f7f7f", "#1b9e77", "#1f4e8c", "#8e44ad", "#c0392b"]):
    phi = Cu / (cmr * Ks) + Cp * np.array([f_ring(k) for k in Ks])
    ax.plot(Ks, phi, color=color, label=f"CMR={cmr}")
    kstar = optimal_K(cmr, Cu, Cp)
    ax.scatter([kstar], [Cu / (cmr * kstar) + Cp * f_ring(kstar)], color=color, zorder=5, s=60, marker="o", edgecolor="k")
ax.set_xlabel("Movement threshold K"); ax.set_ylabel("Analytical per-call signaling cost \u03a6(K)")
ax.set_title("Analytical per-call cost vs. threshold K (Eq. 6, f(K)=3K(K+1)+1, C_u/C_p=20)\ncircles mark K* (Eq. 7, calibrated)")
ax.legend(fontsize=9); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig5_costvsK.png")); plt.close()

cmrs = np.logspace(-1, 1, 40)
fig, ax = plt.subplots(figsize=(7, 5))
for ratio, color in zip([5, 10, 20, 50], ["#1b9e77", "#1f4e8c", "#8e44ad", "#c0392b"]):
    ks = [optimal_K(c, ratio, 1.0) for c in cmrs]
    ax.plot(cmrs, ks, color=color, label=f"C_u:C_p = {ratio}:1")
ax.set_xscale("log"); ax.set_xlabel("Call-to-mobility ratio (CMR)"); ax.set_ylabel("Optimal threshold K*")
ax.set_title("Analytical optimal threshold K* vs. CMR (Eqs. 6-7, calibrated constant)")
ax.legend(fontsize=9); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig6_Kstar_vs_cmr.png")); plt.close()
print("saved fig5_costvsK.png, fig6_Kstar_vs_cmr.png")
