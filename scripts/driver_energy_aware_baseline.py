"""
Energy-aware registration baseline (Priority-1 / Section 2.3 item
requested in review: "Energy-aware schemes... some UEs (IoT) energy-
constrained").

Reuses ATAU-SP's adaptive-threshold/selective-paging mechanism but
computes the threshold K from a *UE-energy* cost ratio rather than the
network-signaling cost ratio C_u:C_p=10:1 used elsewhere. Per the energy
proxy of Section VII-J, a TAU costs the UE roughly 5 mJ (Alsaeedy &
Chong's ~10 mW figure over an assumed ~0.5 s exchange); a paging
response is a much shorter RRC exchange and is assumed here at ~0.1 mJ
(a stated modeling assumption, not a literature figure, exactly as the
energy proxy in the paper already is). That gives an energy cost ratio
of about 50:1 (TAU:paging-response), materially higher than the 10:1
network-signaling ratio, so an energy-optimal threshold is larger
(fewer, more expensive-to-avoid TAUs) than the signaling-cost-optimal
one -- trading additional network-side paging signaling for reduced UE
battery drain. This scheme is directly comparable to plain ATAU-SP on
both metrics.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, json, time
from sim_core import CELLS, N_CELLS, NEIGHBORS, partition_tracking_areas, seed_from
from sim_schemes import (build_population, simulate_population_crossings, Order1Markov,
                          Order2Markov, run_scheme_for_ue, optimal_K, CU_CP_DEFAULT)

TAU_ENERGY_MJ = 5.0
PAGE_RESPONSE_ENERGY_MJ = 0.1
ENERGY_RATIO = TAU_ENERGY_MJ / PAGE_RESPONSE_ENERGY_MJ  # 50:1


def run_comparison(n_ue=100, n_reps=15, cmr_nominal=1.0, sigma=0.6, speed=10.0,
                    ta_size=18, mobility="RWP", d_max=3):
    ta_assign = partition_tracking_areas(CELLS, NEIGHBORS, ta_size)
    out = {s: {"tau": [], "paged": []} for s in ("atau_sp", "atau_sp_energy_aware")}
    for rep in range(n_reps):
        rng = np.random.default_rng(seed_from("energy_aware_eval", rep))
        cmr, lam_m, lam_c = build_population(rng, n_ue, cmr_nominal, sigma, speed, mobility)
        cell_seqs, cross_times = simulate_population_crossings(rng, n_ue, lam_m, mobility)
        call_times = [np.cumsum(rng.exponential(1.0 / max(lc, 1e-6), size=max(20, int(lc * 1200 * 1.5) + 10)))
                      for lc in lam_c]
        call_times = [ct[ct <= 1200.0] for ct in call_times]

        m1 = Order1Markov(); m2 = Order2Markov()
        tau_t = paged_t = 0
        for i in range(n_ue):
            res = run_scheme_for_ue("atau_sp", cell_seqs[i], cross_times[i], call_times[i],
                                     cmr[i], ta_assign, m1, m2, d_max=d_max, dwell_guard=True,
                                     cu=CU_CP_DEFAULT, cp=1.0)
            tau_t += res["n_tau"]; paged_t += res["cells_paged"]
        out["atau_sp"]["tau"].append(tau_t); out["atau_sp"]["paged"].append(paged_t)

        m1e = Order1Markov(); m2e = Order2Markov()
        tau_e = paged_e = 0
        for i in range(n_ue):
            k_energy = optimal_K(cmr[i], cu=ENERGY_RATIO, cp=1.0)
            res = run_scheme_for_ue("atau_sp", cell_seqs[i], cross_times[i], call_times[i],
                                     cmr[i], ta_assign, m1e, m2e, d_max=d_max, dwell_guard=True,
                                     cu=CU_CP_DEFAULT, cp=1.0, k_fixed=k_energy)
            tau_e += res["n_tau"]; paged_e += res["cells_paged"]
        out["atau_sp_energy_aware"]["tau"].append(tau_e)
        out["atau_sp_energy_aware"]["paged"].append(paged_e)
    return out


if __name__ == "__main__":
    t0 = time.time()
    r = run_comparison()
    n_ue, dur = 100, 1000.0
    Cu, Cp = 10.0, 1.0
    for label in ("atau_sp", "atau_sp_energy_aware"):
        tau = np.array(r[label]["tau"]); paged = np.array(r[label]["paged"])
        tau_rate = tau.mean() / (n_ue * dur)
        network_cost = (Cu * tau + Cp * paged).mean()
        ue_energy_proxy = tau.mean() * TAU_ENERGY_MJ / n_ue  # mJ/UE over the run
        print(f"{label:24s} TAU_rate/UE/s={tau_rate:.5f}  network_cost={network_cost:9.1f}  "
              f"UE_energy_proxy(mJ/UE)={ue_energy_proxy:.3f}")
    print(f"t={time.time()-t0:.1f}s")

    with open(os.path.join(os.path.dirname(__file__), "..", "results", "results_energy_aware_baseline.json"), "w") as f:
        json.dump(r, f)
    print("saved results_energy_aware_baseline.json")
