"""
Sensitivity of total signaling cost to the call-arrival process shape.
The main paper assumes Poisson call arrivals (exponential inter-call
times, coefficient of variation cv=1). Real traffic (video, web, IoT)
is typically more bursty/over-dispersed (cv>1) than Poisson. This driver
replaces the Poisson call generator with a Gamma-renewal process at a
fixed mean rate and sweeps cv in {0.5 (sub-Poisson/regular), 1.0
(Poisson, baseline), 2.0, 4.0 (bursty)} to test whether the qualitative
scheme ranking survives non-Poisson arrivals.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, json, time
from sim_core import CELLS, N_CELLS, NEIGHBORS, partition_tracking_areas, seed_from
from sim_schemes import (build_population, simulate_population_crossings, Order1Markov,
                          Order2Markov, run_scheme_for_ue, CU_CP_DEFAULT, gen_gamma_times)


def sweep_call_cv(n_ue=100, n_reps=15, cmr_nominal=1.0, sigma=0.6, speed=10.0, ta_size=18,
                   d_max=3, mobility="RWP", cvs=(0.5, 1.0, 2.0, 4.0),
                   out_path="../results/results_call_burstiness.json"):
    t0 = time.time()
    ta_assign = partition_tracking_areas(CELLS, NEIGHBORS, ta_size)
    schemes = ["static", "distance", "movement", "time", "atau_sp", "atau_sp_ml", "tal"]
    out = {str(cv): {s: {"tau": [], "paged": []} for s in schemes} for cv in cvs}

    for cv in cvs:
        for rep in range(n_reps):
            rng = np.random.default_rng(seed_from("call_cv", rep, cv))
            cmr, lam_m, lam_c = build_population(rng, n_ue, cmr_nominal, sigma, speed, mobility)
            cell_seqs, cross_times = simulate_population_crossings(rng, n_ue, lam_m, mobility)
            call_times = [gen_gamma_times(rng, lc, 1200.0, cv=cv) for lc in lam_c]
            for scheme in schemes:
                m1 = Order1Markov(); m2 = Order2Markov()
                tau_t = paged_t = 0
                for i in range(n_ue):
                    res = run_scheme_for_ue(scheme, cell_seqs[i], cross_times[i], call_times[i],
                                             cmr[i], ta_assign, m1, m2, d_max=d_max, dwell_guard=True,
                                             cu=CU_CP_DEFAULT, cp=1.0)
                    tau_t += res["n_tau"]; paged_t += res["cells_paged"]
                out[str(cv)][scheme]["tau"].append(tau_t)
                out[str(cv)][scheme]["paged"].append(paged_t)
        print(f"cv={cv} done t={time.time()-t0:.1f}s")

    with open(os.path.join(os.path.dirname(__file__), out_path), "w") as f:
        json.dump(out, f)
    print("saved", out_path)
    return out


if __name__ == "__main__":
    sweep_call_cv()
