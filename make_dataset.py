"""Run the tooth FE model over a Latin-hypercube design of experiments.

Inputs   z    number of teeth          12 … 45  (integer)
         x    profile-shift coeff.     -0.5 … +0.8
         rho  cutter tip radius / m    0.20 … 0.40
Output   Y_FE root stress factor (tip load), plus ISO 6336-3 Y_F·Y_S for comparison.
Samples whose tip would be thinner than 0.2 m are rejected (unusable gears).
"""
import json, math, time
import numpy as np
from multiprocessing import Pool
from pathlib import Path
from scipy.stats import qmc
from gearfe import solve_tooth, iso_YF_YS, tip_thickness, ALPHA

HERE = Path(__file__).resolve().parent
LO, HI = np.array([11.5, -0.5, 0.20]), np.array([45.49, 0.8, 0.40])


def run(p):
    z, x, rho = int(round(p[0])), float(p[1]), float(p[2])
    rec = dict(z=z, x=x, rho=rho, sa=tip_thickness(z, x), undercut=bool(z < 2 * (1 - x) / math.sin(ALPHA) ** 2))
    try:
        t = time.time()
        r = solve_tooth(z, x, rho)
        rec.update(Y_FE=r["Y_FE"], r_crit=r["r_crit"], comp=r["comp"], nel=r["nel"], sec=time.time() - t)
        iso = iso_YF_YS(z, x, rho)
        rec.update(YF_iso=iso["YF"], YS_iso=iso["YS"], YFYS_iso=iso["YFYS"])
    except Exception as e:
        rec["error"] = repr(e)
    return rec


if __name__ == "__main__":
    pts = qmc.scale(qmc.LatinHypercube(d=3, seed=7).random(420), LO, HI)
    keep = [p for p in pts if tip_thickness(int(round(p[0])), p[1]) >= 0.2]
    print(len(keep), "valid of", len(pts))
    t0 = time.time()
    with Pool(2) as pool:
        recs = pool.map(run, keep, chunksize=4)
    json.dump(recs, open(HERE / "results" / "fe_dataset.json", "w"), indent=0)
    ok = [r for r in recs if "Y_FE" in r]
    print("done", len(ok), "ok,", len(recs) - len(ok), "failed in %.0f s" % (time.time() - t0))
