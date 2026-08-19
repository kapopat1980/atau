"""
Extends driver_irregular_topology.py's single-realization check to
multiple independent irregular topology realizations, so that
topology-to-topology variance can be reported alongside the existing
replication variance (Section VII-M originally used one realization;
this driver addresses that directly).

Generates N_TOPOLOGIES independent irregular (Delaunay-triangulated,
jittered) layouts, each with an independent random jitter, and reruns
the CMR=1, ~18-cells/TA scheme comparison on each. Reports the
across-topology mean and standard deviation per scheme, next to the
single regular-grid value, so that "one irregular realization might
have been lucky/unlucky" is answered with a real distribution rather
than an assertion.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, json, time
from sim_core import CELLS, N_CELLS, NEIGHBORS, build_irregular_grid, partition_tracking_areas, seed_from
from sim_schemes import (build_population, simulate_population_crossings, Order1Markov,
                          Order2Markov, run_scheme_for_ue, CU_CP_DEFAULT)

N_TOPOLOGIES = 8


def run_comparison(neighbors, ta_size, n_ue=100, n_reps=10, cmr_nominal=1.0,
                    sigma=0.6, speed=10.0, mobility="RWP", d_max=3, tag="topo"):
    ta_assign = partition_tracking_areas(CELLS, neighbors, ta_size)
    schemes = ["static", "distance", "movement", "time", "atau_sp", "atau_sp_ml", "tal"]
    out = {s: {"tau": [], "paged": []} for s in schemes}
    for rep in range(n_reps):
        rng = np.random.default_rng(seed_from(tag, rep, ta_size))
        cmr, lam_m, lam_c = build_population(rng, n_ue, cmr_nominal, sigma, speed, mobility)
        cell_seqs, cross_times = simulate_population_crossings(rng, n_ue, lam_m, mobility)
        call_times = [np.cumsum(rng.exponential(1.0 / max(lc, 1e-6), size=max(20, int(lc * 1200 * 1.5) + 10)))
                      for lc in lam_c]
        call_times = [ct[ct <= 1200.0] for ct in call_times]
        for scheme in schemes:
            m1 = Order1Markov(); m2 = Order2Markov()
            tau_t = paged_t = 0
            for i in range(n_ue):
                res = run_scheme_for_ue(scheme, cell_seqs[i], cross_times[i], call_times[i],
                                         cmr[i], ta_assign, m1, m2, d_max=d_max, dwell_guard=True,
                                         cu=CU_CP_DEFAULT, cp=1.0)
                tau_t += res["n_tau"]; paged_t += res["cells_paged"]
            out[scheme]["tau"].append(tau_t)
            out[scheme]["paged"].append(paged_t)
    return out


if __name__ == "__main__":
    t0 = time.time()
    Cu, Cp = 10.0, 1.0
    schemes = ["static", "distance", "movement", "time", "atau_sp", "atau_sp_ml", "tal"]

    regular_result = run_comparison(NEIGHBORS, 18, tag="regular_multi")
    regular_cost = {s: float((Cu * np.array(regular_result[s]["tau"]) +
                               Cp * np.array(regular_result[s]["paged"])).mean()) for s in schemes}
    print("regular grid:", {k: round(v) for k, v in regular_cost.items()})

    per_topology_costs = {s: [] for s in schemes}
    per_topology_best = []
    for t in range(N_TOPOLOGIES):
        rng_topo = np.random.default_rng(seed_from("irregular_multi_build", t))
        centers, neighbors = build_irregular_grid(rng_topo)
        res = run_comparison(neighbors, 18, tag=f"irregular_multi_{t}")
        costs = {s: float((Cu * np.array(res[s]["tau"]) + Cp * np.array(res[s]["paged"])).mean()) for s in schemes}
        for s in schemes:
            per_topology_costs[s].append(costs[s])
        best = min(costs, key=costs.get)
        per_topology_best.append(best)
        print(f"topology {t+1}/{N_TOPOLOGIES}: {[round(costs[s]) for s in schemes]} best={best} t={time.time()-t0:.1f}s")

    summary = {"regular": regular_cost, "irregular_per_topology": per_topology_costs,
               "irregular_best_per_topology": per_topology_best,
               "irregular_mean": {s: float(np.mean(per_topology_costs[s])) for s in schemes},
               "irregular_std": {s: float(np.std(per_topology_costs[s])) for s in schemes}}

    print("\nirregular mean +- std across", N_TOPOLOGIES, "topologies:")
    for s in schemes:
        print(f"  {s:12s} {summary['irregular_mean'][s]:9.1f} +- {summary['irregular_std'][s]:7.1f}  "
              f"(regular grid: {regular_cost[s]:9.1f})")
    print("best scheme per topology realization:", per_topology_best)

    with open(os.path.join(os.path.dirname(__file__), "..", "results", "results_irregular_topology_multi.json"), "w") as f:
        json.dump(summary, f)
    print("saved results_irregular_topology_multi.json")
