"""Figure 6 (Pareto front) and the FE re-check of the optimiser's chosen designs."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from gearfe import solve_tooth
from optimise import evaluate, Y_fe

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
P = json.load(open(HERE / "results" / "pareto.json"))
par, cur = P["pareto"], P["current"]
dom = {m: json.load(open(HERE / "results" / f"dominance_check_m{m}.json")) for m in ("0.4", "0.5", "0.6")
       if (HERE / "results" / f"dominance_check_m{m}.json").exists()}

# ---- FE re-check: does the surrogate hold for the designs the optimiser picked?
picks = [("current 15/30/75", cur)] + [(f"best SF, m ≥ {m}", d["max_sf"]) for m, d in dom.items()] + \
        [(f"lightest, m ≥ {m}", d["min_mass"]) for m, d in dom.items()]
check = json.load(open(HERE / "results" / "fe_recheck.json")) if (HERE / "results" / "fe_recheck.json").exists() and __import__("sys").argv[-1] == "--plot-only" else []
for name, d in (picks if not check else []):
    for gear, z, x in (("sun", d["Zs"], d["xs"]), ("planet", d["Zp"], -d["xs"])):
        z = int(round(z)); fe = solve_tooth(z, x, d["rho"])["Y_FE"]
        sg = float(Y_fe(np.array([z]), np.array([x]), np.array([d["rho"]]))[0])
        check.append(dict(design=name, gear=gear, z=z, x=round(x, 3), rho=round(d["rho"], 3), Y_FE=fe, Y_sur=sg, err_pct=100 * (sg - fe) / fe))
json.dump(check, open(HERE / "results" / "fe_recheck.json", "w"), indent=1)
for c in check:
    print(f"{c['design']:22s} {c['gear']:6s} z={c['z']:2d} x={c['x']:+.3f} rho={c['rho']:.3f}  FE {c['Y_FE']:.3f}  surrogate {c['Y_sur']:.3f}  ({c['err_pct']:+.2f}%)")

# ---- Figure 6: Pareto front, mass vs minimum safety factor, colour = ratio
fig, ax = plt.subplots(figsize=(8.6, 5.0))
M = np.array([p["mass"] for p in par]); S = np.array([p["SFmin"] for p in par]); I = np.array([p["i"] for p in par])
sc = ax.scatter(M, S, c=I, cmap="viridis", s=26, edgecolor="k", lw=0.3, label="Pareto designs (NSGA-II)")
cb = fig.colorbar(sc, ax=ax); cb.set_label("ratio i  (output torque = 0.37 N·m × i)")
ax.scatter([cur["mass"]], [cur["SFmin"]], marker="*", s=420, color="#e07b00", edgecolor="k", zorder=5, label="current hand design (m 0.6, 15/30/75, 3 planets)")
mk = {"0.4": "D", "0.5": "s", "0.6": "^"}
for m, d in dom.items():
    a, b = d["max_sf"], d["min_mass"]
    ax.plot([b["mass"], cur["mass"], a["mass"]], [b["SFmin"], cur["SFmin"], a["SFmin"]], color="#444", lw=0.8, ls=":")
    ax.scatter([a["mass"], b["mass"]], [a["SFmin"], b["SFmin"]], marker=mk[m], s=60, facecolor="white", edgecolor="#c0392b", lw=1.5, zorder=6,
               label=f"same ratio, better than current (m ≥ {m})")
ax.set_xlabel("gear-set mass  [g]   (sun + planets + ring)"); ax.set_ylabel("smallest safety factor  (bending and contact)")
ax.grid(alpha=0.3); ax.legend(frameon=False, fontsize=8, loc="upper left")
ins = ax.inset_axes([0.62, 0.05, 0.36, 0.36])
ins.scatter([cur["mass"]], [cur["SFmin"]], marker="*", s=300, color="#e07b00", edgecolor="k", zorder=5)
for m, d in dom.items():
    a_, b_ = d["max_sf"], d["min_mass"]
    ins.plot([b_["mass"], cur["mass"], a_["mass"]], [b_["SFmin"], cur["SFmin"], a_["SFmin"]], color="#444", lw=0.8, ls=":")
    ins.scatter([a_["mass"], b_["mass"]], [a_["SFmin"], b_["SFmin"]], marker=mk[m], s=45, facecolor="white", edgecolor="#c0392b", lw=1.4, zorder=6)
    ins.annotate(f"m≥{m}", (a_["mass"], a_["SFmin"]), (5, 0), textcoords="offset points", fontsize=7, va="center")
    ins.annotate(f"m≥{m}", (b_["mass"], b_["SFmin"]), (0, {"0.4": -11, "0.5": 8, "0.6": -11}[m]), textcoords="offset points", fontsize=7, ha="center")
ins.set_xlim(66.2, 71.2); ins.set_ylim(1.765, 1.83); ins.tick_params(labelsize=7); ins.grid(alpha=0.3)
ins.set_title("zoom: hand design is within 1–4% of the front", fontsize=7.5)
ax.indicate_inset_zoom(ins, edgecolor="#888")
ax.set_title("Mass vs safety: every design meets 5.4 ≤ i ≤ 8, Ø45 ring, all planetary rules", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig6_pareto.png", dpi=170); plt.close(fig)
print("figure done")
