"""Is the hand design Pareto-optimal? Two constrained single-objective searches around it."""
import json, numpy as np
from pymoo.core.problem import Problem
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.optimize import minimize
import sys
from optimise import evaluate, XL as XL0, XU, Round, T_MOTOR, ETA
MMIN = float(sys.argv[1]) if len(sys.argv) > 1 else 0.4
XL = XL0.copy(); XL[0] = {0.4: 0, 0.5: 1, 0.6: 2}[MMIN]
from pathlib import Path
HERE = Path(__file__).resolve().parent
cur = evaluate(np.array([[2, 15, 30, 0, 0.30, 8.0, 0.38]]))
M0, S0, I0 = cur["mass"][0], cur["SF"][0].min(), cur["i"][0]

class P(Problem):
    def __init__(self, mode): self.mode = mode; super().__init__(n_var=7, n_obj=1, n_ieq_constr=19, xl=XL, xu=XU)
    def _evaluate(self, X, out, *a, **k):
        r = evaluate(X); sf = r["SF"].min(1)
        if self.mode == "max_sf":
            out["F"] = -sf; extra = np.c_[r["mass"] - M0, I0 - r["i"] - 1e-9]
        else:
            out["F"] = r["mass"]; extra = np.c_[S0 - sf, I0 - r["i"] - 1e-9]
        out["G"] = np.c_[r["G"], extra]

out = {}
for mode in ["max_sf", "min_mass"]:
    best = None
    for seed in range(4):
        res = minimize(P(mode), GA(pop_size=150, repair=Round(), eliminate_duplicates=True), ("n_gen", 250), seed=seed, verbose=False)
        if res.X is None: continue
        r = evaluate(res.X.reshape(1, -1)); val = float(res.F[0])
        if best is None or val < best[0]: best = (val, r)
    v, r = best
    d = {k: float(r[k][0]) for k in ["m", "Zs", "Zp", "Zr", "n", "xs", "b", "rho", "i", "mass"]}; d["SF"] = r["SF"][0].round(3).tolist(); d["SFmin"] = float(r["SF"][0].min())
    out[mode] = d
    print(mode, d)
print("current mass %.1f SFmin %.3f i %.2f" % (M0, S0, I0))
json.dump(dict(current=dict(mass=M0, SFmin=float(S0), i=float(I0)), **out), open(HERE / "results" / f"dominance_check_m{MMIN}.json", "w"), indent=1)
