"""Multi-objective optimisation of the planetary stage with the FE surrogate (NSGA-II).

Design variables   module m (0.4 … 1.0, standard values), sun teeth Zs, planet teeth Zp,
                   planets n (3/4/5), sun profile shift xs (zero-sum: xp = xr = -xs),
                   face width b, cutter tip radius rho*
Objectives         minimise gear-set mass, maximise the smallest safety factor,
                   maximise output torque (ratio i) within the QDD window
Constraints        5.4 <= i <= 8 (reflected inertia <= 64x), face width <= 10 mm (length budget), ring pitch Ø <= 45 mm (fits inside the Ø53 bell),
                   assembly (Zs+Zr)/n integer, planet tip gap >= 1 mm, no undercut,
                   tip thickness >= 0.25 m, contact ratios >= 1.2, planet rim for MR105,
                   sun root >= Ø6, all safety factors >= 1.5 (bending) / 1.2 (contact)
Loads              motor 0.382 N·m (30 A), K = Ko·Kv·Km = 2.73, load sharing Kγ(n)
"""
import json, math, pickle
import numpy as np
from pathlib import Path
from pymoo.core.problem import Problem
from pymoo.core.repair import Repair
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from gearfe import iso_YF_YS, tip_thickness, inv
from train_surrogate import GPRes  # noqa: F401

HERE = Path(__file__).resolve().parent
SUR = pickle.load(open(HERE / "results" / "surrogate_gp_residual.pkl", "rb"))
MODULES = np.array([0.4, 0.5, 0.6, 0.7, 0.8, 1.0])
A = math.radians(20)
T_MOTOR, ETA, K = 0.382, 0.97, 1.5 * 1.4 * 1.3
KGAM = {3: 1.25, 4: 1.35, 5: 1.45}
S_SUN, S_PLANET, S_CONTACT, CP = 300.0, 210.0, 1200.0, 191.0
RHO_ST = 7.85e-3  # g/mm^3

#          m_idx  Zs   Zp  n_idx  xs     b     rho
XL = np.array([0, 12, 12, 0, -0.20, 4.0, 0.25])
XU = np.array([5, 30, 45, 2, 0.50, 10.0, 0.40])
INT = [0, 1, 2, 3]


def Y_fe(z, x, rho):
    iso = np.array([iso_YF_YS(zz, xx, rr)["YFYS"] for zz, xx, rr in zip(z, x, rho)])
    return SUR.predict(np.c_[1.0 / np.asarray(z, float), x, rho], iso)


def eps_ext(z1, x1, z2, x2, m):
    ra1, ra2 = m * (z1 + 2 + 2 * x1) / 2, m * (z2 + 2 + 2 * x2) / 2
    rb1, rb2 = m * z1 * math.cos(A) / 2, m * z2 * math.cos(A) / 2
    a = m * (z1 + z2) / 2
    return (math.sqrt(ra1**2 - rb1**2) + math.sqrt(ra2**2 - rb2**2) - a * math.sin(A)) / (math.pi * m * math.cos(A))


def eps_int(zp, xp, zr, xr, m):
    rap, rar = m * (zp + 2 + 2 * xp) / 2, m * (zr - 2 + 2 * xr) / 2
    rbp, rbr = m * zp * math.cos(A) / 2, m * zr * math.cos(A) / 2
    a = m * (zr - zp) / 2
    if rar <= rbr:
        return 0.0
    return (math.sqrt(rap**2 - rbp**2) - math.sqrt(rar**2 - rbr**2) + a * math.sin(A)) / (math.pi * m * math.cos(A))


def evaluate(V):
    """V: (N,7) design vectors -> dict of arrays (objectives, constraints, details)."""
    V = np.atleast_2d(V).astype(float)
    m = MODULES[np.clip(np.round(V[:, 0]).astype(int), 0, 5)]
    Zs, Zp = np.round(V[:, 1]).astype(int), np.round(V[:, 2]).astype(int)
    n = np.array([3, 4, 5])[np.clip(np.round(V[:, 3]).astype(int), 0, 2)]
    xs, b, rho = V[:, 4], V[:, 5], V[:, 6]
    xp = -xs; xr = -xs
    Zr = Zs + 2 * Zp
    i = 1 + Zr / Zs
    ds, dp = m * Zs, m * Zp
    a = m * (Zs + Zp) / 2
    dap = m * (Zp + 2 + 2 * xp)
    F = 2 * T_MOTOR * 1000 / ds / n * np.array([KGAM[k] for k in n])            # N per mesh
    Ys, Yp = Y_fe(Zs, xs, rho), Y_fe(Zp, xp, rho)
    sb_s = F / (b * m) * Ys * K
    sb_p = F / (b * m) * Yp * K
    I_sp = math.cos(A) * math.sin(A) / 2 * (Zp / Zs) / (Zp / Zs + 1)
    I_pr = math.cos(A) * math.sin(A) / 2 * (Zr / Zp) / (Zr / Zp - 1)
    sc_sp = CP * np.sqrt(F * K / (ds * b * I_sp))
    sc_pr = CP * np.sqrt(F * K / (dp * b * I_pr))
    SF = np.c_[S_SUN / sb_s, S_PLANET / sb_p, S_CONTACT / sc_sp, S_CONTACT / sc_pr]
    # masses (steel): sun and planets as discs at pitch Ø (planet minus Ø10 bore), ring as annulus with 2.5 mm rim
    d_fr = m * (Zr + 2.5 + 2 * xr)
    mass = RHO_ST * (math.pi / 4) * (ds**2 * b + n * (dp**2 - 10**2) * b + ((d_fr + 5.0) ** 2 - (m * Zr) ** 2) * (b + 1))
    eps1 = np.array([eps_ext(*t) for t in zip(Zs, xs, Zp, xp, m)])
    eps2 = np.array([eps_int(*t) for t in zip(Zp, xp, Zr, xr, m)])
    sa_s = np.array([tip_thickness(z, x) for z, x in zip(Zs, xs)])
    sa_p = np.array([tip_thickness(z, x) for z, x in zip(Zp, xp)])
    zmin = lambda x: 2 * (1 - x) / math.sin(A) ** 2
    G = np.c_[
        5.4 - i, i - 8, m * Zr - 45.0,
        ((Zs + Zr) % n) - 0.5,
        1.0 - (2 * a * np.sin(np.pi / n) - dap),
        zmin(xs) - Zs, zmin(xp) - Zp,
        0.25 - sa_s, 0.25 - sa_p,
        1.2 - eps1, 1.2 - eps2,
        (10 + 5.4 * m) - m * (Zp - 2.5 + 2 * xp),
        6.0 - m * (Zs - 2.5 + 2 * xs),
        1.5 - SF[:, 0], 1.5 - SF[:, 1], 1.2 - SF[:, 2], 1.2 - SF[:, 3],
    ]
    Fobj = np.c_[mass, -SF.min(axis=1), -T_MOTOR * i * ETA]
    return dict(F=Fobj, G=G, m=m, Zs=Zs, Zp=Zp, Zr=Zr, n=n, xs=xs, b=b, rho=rho, i=i, mass=mass, SF=SF,
                Ys=Ys, Yp=Yp, eps1=eps1, eps2=eps2, T_out=T_MOTOR * i * ETA)


class Gear(Problem):
    def __init__(self):
        super().__init__(n_var=7, n_obj=3, n_ieq_constr=17, xl=XL, xu=XU)

    def _evaluate(self, X, out, *a, **k):
        r = evaluate(X)
        out["F"], out["G"] = r["F"], r["G"]


class Round(Repair):
    def _do(self, problem, X, **kw):
        X[:, INT] = np.round(X[:, INT])
        return X


if __name__ == "__main__":
    current = np.array([[2, 15, 30, 0, 0.30, 8.0, 0.38]])
    cur = evaluate(current)
    print("current design: mass %.1f g, SF %s, Y_s %.3f, Y_p %.3f, violated %s" % (
        cur["mass"][0], np.round(cur["SF"][0], 2), cur["Ys"][0], cur["Yp"][0], np.where(cur["G"][0] > 0)[0]))
    res = minimize(Gear(), NSGA2(pop_size=200, repair=Round(), eliminate_duplicates=True), ("n_gen", 200), seed=3, verbose=False)
    X = res.X
    r = evaluate(X)
    keys = ["m", "Zs", "Zp", "Zr", "n", "xs", "b", "rho", "i", "mass", "T_out", "Ys", "Yp", "eps1", "eps2"]
    pareto = [dict({k: float(r[k][j]) for k in keys}, SF=r["SF"][j].tolist(), SFmin=float(r["SF"][j].min())) for j in range(len(X))]
    pareto.sort(key=lambda p: (p["i"], p["mass"]))
    curd = dict({k: float(cur[k][0]) for k in keys}, SF=cur["SF"][0].tolist(), SFmin=float(cur["SF"][0].min()))
    json.dump(dict(pareto=pareto, current=curd, n_eval=int(res.algorithm.evaluator.n_eval)), open(HERE / "results" / "pareto.json", "w"), indent=1)
    print("evaluations", res.algorithm.evaluator.n_eval, "pareto designs", len(pareto))
    for p in pareto[:: max(1, len(pareto) // 15)]:
        print("m %.1f  %2d/%2d/%3d n%d xs %+.2f b %4.1f rho %.2f  i %.2f  mass %5.1f g  SFmin %.2f  SF %s" % (
            p["m"], p["Zs"], p["Zp"], p["Zr"], p["n"], p["xs"], p["b"], p["rho"], p["i"], p["mass"], p["SFmin"], np.round(p["SF"], 2)))
