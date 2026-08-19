import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, json, time, sys
from collections import defaultdict
from sim_core import (CELLS, N_CELLS, NEIGHBORS, ring_cells, partition_tracking_areas, seed_from)
from sim_schemes import (build_population, simulate_population_crossings, Order1Markov,
                          Order2Markov, run_scheme_for_ue, optimal_K, CU_CP_DEFAULT)

def main(n_ue=100, n_reps=15, cmr_nominal=1.0, sigma=0.6, speed=10.0, ta_size=18,
         d_max=3, mobilities=("RWP", "GM", "RPGM"), out_path="results_main.json"):
    t0 = time.time()
    ta_assign = partition_tracking_areas(CELLS, NEIGHBORS, ta_size)
    schemes = ["static", "distance", "movement", "time", "atau_sp", "atau_sp_ml", "tal"]
    results = {m: {s: {"tau": [], "paged": [], "calls": [], "delay": []} for s in schemes} for m in mobilities}

    for mobility in mobilities:
        for rep in range(n_reps):
            rng = np.random.default_rng(seed_from(mobility, rep, "main"))
            cmr, lam_m, lam_c = build_population(rng, n_ue, cmr_nominal, sigma, speed, mobility)
            cell_seqs, cross_times = simulate_population_crossings(rng, n_ue, lam_m, mobility)
            call_times = [np.cumsum(rng.exponential(1.0 / max(lc, 1e-6), size=max(20, int(lc * 1200 * 1.5) + 10)))
                          for lc in lam_c]
            call_times = [ct[ct <= 1200.0] for ct in call_times]

            for scheme in schemes:
                m1 = Order1Markov(); m2 = Order2Markov()
                agg = dict(tau=0, paged=0, calls=0, delays=[])
                for i in range(n_ue):
                    out = run_scheme_for_ue(scheme, cell_seqs[i], cross_times[i], call_times[i],
                                             cmr[i], ta_assign, m1, m2, d_max=d_max,
                                             dwell_guard=True, cu=CU_CP_DEFAULT, cp=1.0,
                                             track_delay=(scheme in ("atau_sp", "atau_sp_ml")))
                    agg["tau"] += out["n_tau"]
                    agg["paged"] += out["cells_paged"]
                    agg["calls"] += out["n_calls"]
                    if not np.isnan(out["mean_delay"]):
                        agg["delays"].append(out["mean_delay"])
                results[mobility][scheme]["tau"].append(agg["tau"])
                results[mobility][scheme]["paged"].append(agg["paged"])
                results[mobility][scheme]["calls"].append(agg["calls"])
                results[mobility][scheme]["delay"].append(np.mean(agg["delays"]) if agg["delays"] else np.nan)
            print(f"{mobility} rep {rep+1}/{n_reps} done, t={time.time()-t0:.1f}s", file=sys.stderr)

    with open(out_path, "w") as f:
        json.dump(results, f)
    print(f"Saved {out_path}, total time {time.time()-t0:.1f}s", file=sys.stderr)
    return results

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n_ue", type=int, default=100)
    p.add_argument("--n_reps", type=int, default=15)
    p.add_argument("--ta_size", type=int, default=18)
    p.add_argument("--out", type=str, default="results_main.json")
    args = p.parse_args()
    main(n_ue=args.n_ue, n_reps=args.n_reps, ta_size=args.ta_size, out_path=args.out)
