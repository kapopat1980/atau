"""
Validates that the paper's main findings (scheme ranking, TAL/ATAU-SP/
ATAU-SP-ML dominance over classical baselines) are not an artifact of the
regular hexagonal-grid topology used elsewhere. Rebuilds the 37-cell
network as an irregular, jittered/Delaunay-triangulated layout and reruns
the CMR=1 scheme comparison and the tracking-area-size sweep on it.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, json, time
from sim_core import (CELLS, N_CELLS, NEIGHBORS, build_irregular_grid,
                       partition_tracking_areas, seed_from)
from sim_schemes import (build_population, simulate_population_crossings, Order1Markov,
                          Order2Markov, run_scheme_for_ue, CU_CP_DEFAULT)


def run_comparison(neighbors, ta_size, n_ue=100, n_reps=15, cmr_nominal=1.0,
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
    rng_topo = np.random.default_rng(seed_from("irregular_topology_build", 0))
    centers, irregular_neighbors = build_irregular_grid(rng_topo)

    results = {}
    for ta_size in (5, 12, 18, 37):
        print(f"regular  ta_size={ta_size}", flush=True)
        results.setdefault("regular", {})[ta_size] = run_comparison(
            NEIGHBORS, ta_size, tag="regular_topo")
        print(f"irregular ta_size={ta_size}", flush=True)
        results.setdefault("irregular", {})[ta_size] = run_comparison(
            irregular_neighbors, ta_size, tag="irregular_topo")
        print(f"  done t={time.time()-t0:.1f}s", flush=True)

    with open(os.path.join(os.path.dirname(__file__), "..", "results", "results_irregular_topology.json"), "w") as f:
        json.dump(results, f)
    print("saved results_irregular_topology.json")
