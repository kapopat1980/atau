import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, json, time, sys
from sim_core import CELLS, N_CELLS, NEIGHBORS, partition_tracking_areas, seed_from
from sim_schemes import (build_population, simulate_population_crossings, Order1Markov,
                          Order2Markov, run_scheme_for_ue)

def sweep_ratio(n_ue=100, n_reps=12, cmr_nominal=1.0, sigma=0.6, speed=10.0, ta_size=18,
                 d_max=3, mobility="RWP", ratios=(5.0, 10.0, 20.0, 50.0), out_path="../results/results_cost_ratio_sweep.json"):
    t0 = time.time()
    ta_assign = partition_tracking_areas(CELLS, NEIGHBORS, ta_size)
    schemes = ["static", "distance", "movement", "time", "atau_sp", "atau_sp_ml", "tal"]
    out = {str(r): {s: {"tau": [], "paged": []} for s in schemes} for r in ratios}

    for ratio in ratios:
        cu, cp = ratio, 1.0
        for rep in range(n_reps):
            rng = np.random.default_rng(seed_from("ratio", rep, ratio))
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
                                             cu=cu, cp=cp)
                    tau_t += res["n_tau"]; paged_t += res["cells_paged"]
                out[str(ratio)][scheme]["tau"].append(tau_t)
                out[str(ratio)][scheme]["paged"].append(paged_t)
        print(f"ratio={ratio} done t={time.time()-t0:.1f}s", file=sys.stderr)

    with open(out_path, "w") as f:
        json.dump(out, f)
    print(f"saved {out_path}", file=sys.stderr)
    return out

if __name__ == "__main__":
    sweep_ratio()
