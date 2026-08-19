import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, json, time, sys
from sim_core import CELLS, N_CELLS, NEIGHBORS, partition_tracking_areas, seed_from
from sim_schemes import (build_population, simulate_population_crossings, Order1Markov,
                          Order2Markov, run_scheme_for_ue, CU_CP_DEFAULT)

def sweep_cmr(n_ue=100, n_reps=15, sigma=0.6, speed=10.0, ta_size=18, d_max=3,
              mobility="RWP", cmr_list=(0.1, 0.5, 1.0, 5.0, 10.0), out_path="results_cmr_sweep.json"):
    t0 = time.time()
    ta_assign = partition_tracking_areas(CELLS, NEIGHBORS, ta_size)
    schemes = ["static", "distance", "movement", "time", "atau_sp", "atau_sp_ml", "tal"]
    out = {str(c): {s: {"tau": [], "paged": [], "calls": []} for s in schemes} for c in cmr_list}

    for cmr_nominal in cmr_list:
        for rep in range(n_reps):
            rng = np.random.default_rng(seed_from(mobility, rep, cmr_nominal, "sweep"))
            cmr, lam_m, lam_c = build_population(rng, n_ue, cmr_nominal, sigma, speed, mobility)
            cell_seqs, cross_times = simulate_population_crossings(rng, n_ue, lam_m, mobility)
            call_times = [np.cumsum(rng.exponential(1.0 / max(lc, 1e-6), size=max(20, int(lc * 1200 * 1.5) + 10)))
                          for lc in lam_c]
            call_times = [ct[ct <= 1200.0] for ct in call_times]
            for scheme in schemes:
                m1 = Order1Markov(); m2 = Order2Markov()
                tau_t = paged_t = calls_t = 0
                for i in range(n_ue):
                    res = run_scheme_for_ue(scheme, cell_seqs[i], cross_times[i], call_times[i],
                                             cmr[i], ta_assign, m1, m2, d_max=d_max, dwell_guard=True,
                                             cu=CU_CP_DEFAULT, cp=1.0)
                    tau_t += res["n_tau"]; paged_t += res["cells_paged"]; calls_t += res["n_calls"]
                out[str(cmr_nominal)][scheme]["tau"].append(tau_t)
                out[str(cmr_nominal)][scheme]["paged"].append(paged_t)
                out[str(cmr_nominal)][scheme]["calls"].append(calls_t)
        print(f"CMR={cmr_nominal} done t={time.time()-t0:.1f}s", file=sys.stderr)

    with open(out_path, "w") as f:
        json.dump(out, f)
    print(f"saved {out_path}", file=sys.stderr)
    return out

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n_ue", type=int, default=100)
    p.add_argument("--n_reps", type=int, default=15)
    p.add_argument("--ta_size", type=int, default=18)
    p.add_argument("--mobility", type=str, default="RWP")
    p.add_argument("--out", type=str, default="results_cmr_sweep.json")
    a = p.parse_args()
    sweep_cmr(n_ue=a.n_ue, n_reps=a.n_reps, ta_size=a.ta_size, mobility=a.mobility, out_path=a.out)
