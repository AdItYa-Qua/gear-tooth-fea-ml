"""Figures 3-5: surrogate accuracy, learning curve, and the FE-vs-ISO map."""
import json, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from gearfe import iso_YF_YS, tip_thickness
from train_surrogate import GPRes  # noqa: F401  (needed to unpickle)

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
d = json.load(open(HERE / "results" / "fe_dataset.json"))
S = json.load(open(HERE / "results" / "surrogate_results.json"))
Y = np.array([r["Y_FE"] for r in d]); te = np.array(S["test_idx"])
sur = pickle.load(open(HERE / "results" / "surrogate_gp_residual.pkl", "rb"))

# ---- Figure 3: parity plots on the held-out test set
names = ["ISO-calibrated", "Boosting", "MLP", "GP-residual"]
fig, axs = plt.subplots(1, 4, figsize=(13, 3.6), sharex=True, sharey=True)
lo, hi = Y[te].min() * 0.97, Y[te].max() * 1.03
for ax, n in zip(axs, names):
    p = np.array(S["test_pred"][n]); t = S["results"][n]["test"]
    ax.plot([lo, hi], [lo, hi], color="#999", lw=1)
    ax.scatter(Y[te], p, s=12, color="#1d2bd8" if n == "GP-residual" else "#555", alpha=0.75)
    ax.set_title(f"{n}\nmean error {t['mape']:.2f}%, worst {t['max_pct']:.1f}%", fontsize=9.5)
    ax.set_xlabel("FE  Y_FE"); ax.grid(alpha=0.3)
axs[0].set_ylabel("predicted  Y_FE")
fig.suptitle(f"Held-out test set ({len(te)} FE runs the models never saw)", fontsize=10.5, y=1.02)
fig.tight_layout(); fig.savefig(OUT / "fig3_parity.png", dpi=170, bbox_inches="tight"); plt.close(fig)

# ---- Figure 4: learning curve
lc = S["learning_curve"]
fig, ax = plt.subplots(figsize=(7, 3.8))
sty = {"GP-residual": ("#1d2bd8", "o-", "GP on FE/ISO ratio (physics-informed)"), "GP": ("#7f77dd", "s--", "GP on Y_FE directly"),
       "Boosting": ("#888", "^-", "gradient boosting"), "ISO-calibrated": ("#c0392b", ":", "ISO 6336 × fitted constant")}
for k, (c, ls, lab) in sty.items():
    ax.plot(lc["sizes"], lc["mape"][k], ls, color=c, label=lab)
ax.axhspan(0, 0.5, color="#e8f5ec", zorder=0); ax.text(22, 0.4, "below FE mesh error (≈0.5%)", fontsize=8.5, color="#0f7a3d")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("number of FE runs used for training"); ax.set_ylabel("test mean error  [%]")
ax.set_xticks(lc["sizes"]); ax.set_xticklabels(lc["sizes"]); ax.grid(alpha=0.3, which="both"); ax.legend(frameon=False, fontsize=8.5)
ax.set_title("How many FE runs does each model need?", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig4_learning_curve.png", dpi=170); plt.close(fig)

# ---- Figure 5: response curves and the FE/ISO map at rho* = 0.38
rho = 0.38
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.6))
ax = axs[0]
cols = plt.cm.viridis(np.linspace(0.05, 0.9, 5))
for z, c in zip([12, 15, 20, 30, 45], cols):
    xs = np.linspace(-0.5, 0.8, 120)
    ok = np.array([tip_thickness(z, xx) >= 0.2 for xx in xs]); xs = xs[ok]
    F = np.c_[np.full(len(xs), 1 / z), xs, np.full(len(xs), rho)]
    iso = np.array([iso_YF_YS(z, xx, rho)["YFYS"] for xx in xs])
    ax.plot(xs, sur.predict(F, iso), color=c, lw=2, label=f"z = {z}")
    ax.plot(xs, iso, color=c, lw=1, ls="--")
    pts = [r for r in d if r["z"] == z and abs(r["rho"] - rho) < 0.03]
    ax.scatter([r["x"] for r in pts], [r["Y_FE"] for r in pts], color=c, s=18, edgecolor="k", lw=0.4, zorder=3)
ax.scatter([0.3], [sur.predict(np.c_[[1 / 15], [0.3], [rho]], np.array([iso_YF_YS(15, 0.3, rho)["YFYS"]]))[0]], marker="*", s=220, color="#e07b00", edgecolor="k", zorder=5, label="our sun (15T, +0.30)")
ax.scatter([-0.3], [sur.predict(np.c_[[1 / 30], [-0.3], [rho]], np.array([iso_YF_YS(30, -0.3, rho)["YFYS"]]))[0]], marker="*", s=220, color="#c0392b", edgecolor="k", zorder=5, label="our planet (30T, −0.30)")
ax.set_ylim(3.2, 8.0); ax.set_xlabel("profile shift  x"); ax.set_ylabel("root stress factor  Y_FE  (tip load)")
ax.grid(alpha=0.3); ax.legend(frameon=False, fontsize=8, ncol=2)
ax.set_title("Surrogate (solid) vs ISO 6336 (dashed), dots = FE runs, ρ* = 0.38", fontsize=9.5)
ax = axs[1]
zz, xx = np.meshgrid(np.arange(12, 46), np.linspace(-0.5, 0.8, 80))
ratio = np.full(zz.shape, np.nan)
for i in range(zz.shape[0]):
    for j in range(zz.shape[1]):
        z, x = zz[i, j], xx[i, j]
        if tip_thickness(z, x) >= 0.2:
            iso = iso_YF_YS(z, x, rho)["YFYS"]
            ratio[i, j] = sur.predict(np.c_[[1 / z], [x], [rho]], np.array([iso]))[0] / iso
cs = ax.contourf(zz, xx, ratio, levels=np.arange(0.88, 1.13, 0.02), cmap="RdBu_r", extend="both")
ax.contour(zz, xx, ratio, levels=[1.0], colors="k", linewidths=1.5)
ax.plot(np.arange(12, 46), 1 - np.arange(12, 46) * np.sin(np.radians(20)) ** 2 / 2, color="#444", ls=":", lw=1.2)
ax.text(17.3, 0.02, "undercut\nbelow dotted line", fontsize=8.5, color="#222", rotation=-33)
ax.text(13.5, -0.45, "ISO unsafe", fontsize=9, color="#7a1010", fontweight="bold")
ax.text(33, 0.62, "ISO conservative", fontsize=9.5, color="white", fontweight="bold")
ax.set_ylim(-0.5, 0.8)
ax.plot([15], [0.3], "*", ms=14, color="#e07b00", mec="k"); ax.plot([30], [-0.3], "*", ms=14, color="#c0392b", mec="k")
cb = fig.colorbar(cs, ax=ax); cb.set_label("FE / ISO 6336  (Y_FE / Y_F·Y_S)")
ax.set_xlabel("number of teeth  z"); ax.set_ylabel("profile shift  x"); ax.set_title("Where ISO 6336 is safe: FE/ISO ratio, ρ* = 0.38", fontsize=9.5)
fig.tight_layout(); fig.savefig(OUT / "fig5_response_and_iso_map.png", dpi=170); plt.close(fig)
print("figures done")
