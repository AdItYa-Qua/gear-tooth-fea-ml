"""Train and compare surrogate models for the FE root stress factor Y_FE(z, x, rho).

Models
  ISO-calibrated   Y = c * Y_F*Y_S (ISO)               physics only, one fitted constant
  GP               Gaussian process on (1/z, x, rho)   pure data-driven
  GP-residual      ISO * GP(1/z, x, rho)               physics-informed: GP learns FE/ISO
  Boosting         HistGradientBoosting on (1/z, x, rho)
  MLP              2x32 neural network on (1/z, x, rho)
"""
import json, time, pickle
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split, KFold
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as C
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from gearfe import iso_YF_YS

HERE = Path(__file__).resolve().parent
d = json.load(open(HERE / "results" / "fe_dataset.json"))
Z = np.array([r["z"] for r in d], float); X = np.array([r["x"] for r in d]); RHO = np.array([r["rho"] for r in d])
Y = np.array([r["Y_FE"] for r in d]); ISO = np.array([r["YFYS_iso"] for r in d])
F = np.c_[1.0 / Z, X, RHO]


def gp():
    k = C(1.0) * Matern(length_scale=[0.05, 0.5, 0.1], nu=2.5) + WhiteKernel(1e-4, (1e-8, 1e-1))
    return make_pipeline(StandardScaler(), GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=3, random_state=0))


class IsoCal:
    def fit(self, F, y, iso): self.c = float(np.sum(y * iso) / np.sum(iso * iso)); return self
    def predict(self, F, iso): return self.c * iso


class GPRes:
    def fit(self, F, y, iso): self.m = gp().fit(F, y / iso); return self
    def predict(self, F, iso): return iso * self.m.predict(F)


class Wrap:
    def __init__(self, est): self.est = est
    def fit(self, F, y, iso): self.est.fit(F, y); return self
    def predict(self, F, iso): return self.est.predict(F)


MODELS = {
    "ISO-calibrated": lambda: IsoCal(),
    "GP": lambda: Wrap(gp()),
    "GP-residual": lambda: GPRes(),
    "Boosting": lambda: Wrap(HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=15, random_state=0)),
    "MLP": lambda: Wrap(make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 32), activation="tanh", solver="lbfgs", alpha=1e-5, max_iter=20000, random_state=0))),
}


def metrics(y, p):
    e = (p - y) / y
    return dict(rmse=float(np.sqrt(np.mean((p - y) ** 2))), mape=float(np.mean(np.abs(e)) * 100), max_pct=float(np.max(np.abs(e)) * 100))


if __name__ == "__main__":
    idx_tr, idx_te = train_test_split(np.arange(len(Y)), test_size=0.2, random_state=1)
    res = {}
    preds = {}
    for name, mk in MODELS.items():
        # 5-fold CV on the training set
        cv = []
        for a, b in KFold(5, shuffle=True, random_state=0).split(idx_tr):
            ia, ib = idx_tr[a], idx_tr[b]
            m = mk().fit(F[ia], Y[ia], ISO[ia]); cv.append(metrics(Y[ib], m.predict(F[ib], ISO[ib]))["mape"])
        m = mk().fit(F[idx_tr], Y[idx_tr], ISO[idx_tr])
        t = time.time(); p = m.predict(F[idx_te], ISO[idx_te]); dt = (time.time() - t) / len(idx_te)
        res[name] = dict(cv_mape=float(np.mean(cv)), test=metrics(Y[idx_te], p), sec_per_pred=dt)
        preds[name] = p.tolist()
        print(f"{name:15s} CV MAPE {np.mean(cv):5.2f}%  test MAPE {res[name]['test']['mape']:5.2f}%  max {res[name]['test']['max_pct']:5.2f}%")

    # learning curve for the two GP variants and boosting
    sizes = [20, 40, 80, 120, 180, 250, len(idx_tr)]
    lc = {k: [] for k in ["GP", "GP-residual", "Boosting", "ISO-calibrated"]}
    rng = np.random.default_rng(0)
    for n in sizes:
        for k in lc:
            errs = []
            for rep in range(3 if n < len(idx_tr) else 1):
                sub = rng.choice(idx_tr, n, replace=False) if n < len(idx_tr) else idx_tr
                m = MODELS[k]().fit(F[sub], Y[sub], ISO[sub]); errs.append(metrics(Y[idx_te], m.predict(F[idx_te], ISO[idx_te]))["mape"])
            lc[k].append(float(np.mean(errs)))
    print("learning curve", sizes, {k: [round(v, 2) for v in vals] for k, vals in lc.items()})

    # final model: physics-informed GP on all data, saved for the optimiser
    GPRes.__module__ = "train_surrogate"   # so the pickle loads from any script
    final = GPRes().fit(F, Y, ISO)
    pickle.dump(final, open(HERE / "results" / "surrogate_gp_residual.pkl", "wb"))
    json.dump(dict(results=res, learning_curve=dict(sizes=sizes, mape=lc), test_idx=idx_te.tolist(), test_pred=preds,
                   kernel=str(final.m[-1].kernel_)), open(HERE / "results" / "surrogate_results.json", "w"), indent=1)
    print("final kernel", final.m[-1].kernel_)
