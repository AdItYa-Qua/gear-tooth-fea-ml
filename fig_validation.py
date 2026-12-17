"""Figure 1 (FE model of the sun tooth) and Figure 2 (mesh convergence)."""
import math, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from pathlib import Path
from gearfe import generate_sector, solve_tooth, iso_YF_YS

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"; OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

# ---- Figure 1: generated sun tooth, mesh and max principal stress
z, x, rho = 15, 0.3, 0.38
res = solve_tooth(z, x, rho, return_fields=True)
m, s1, R = res["mesh"], res["s1"], res["R"]
nv = m.p.shape[1]
tri = mtri.Triangulation(m.p[0], m.p[1], m.t.T)
fig, axs = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw=dict(width_ratios=[1, 1.25]))
ax = axs[0]
ax.triplot(tri, lw=0.25, color="#4a5568")
ax.set_aspect("equal"); ax.axis("off")
ax.set_title("Generated 3-tooth sector and graded mesh\n(15 teeth, x = +0.30, ρ* = 0.38; %d elements, P2)" % m.t.shape[1], fontsize=10)
ax = axs[1]
v = np.clip(s1[:nv], -2, None)
tc = ax.tricontourf(tri, v, levels=np.linspace(-2, res["Y_FE"], 24), cmap="turbo", extend="both")
ax.triplot(tri, lw=0.08, color="k", alpha=0.25)
cx, cy = res["loc"]
ax.plot(cx, cy, "o", ms=9, mfc="none", mec="k", mew=1.6)
ax.annotate("max σ₁ at fillet\nY_FE = %.2f" % res["Y_FE"], (cx, cy), (cx + 1.0, cy - 1.0), fontsize=9.5,
            arrowprops=dict(arrowstyle="->", lw=1))
# load arrow at the tip
ra = R["ra"]
bx = m.p[:, m.boundary_nodes()]
rb = np.hypot(*bx); sel = (bx[0] > 0) & (bx[0] < 1.2) & (np.abs(rb - (ra - 0.04)) < 0.03)
px, py = bx[:, sel][:, np.argmin(np.abs(rb[sel] - (ra - 0.04)))]
ax.annotate("", (px, py), (px + 1.0, py + 0.35), arrowprops=dict(arrowstyle="-|>", lw=2, color="#c0392b"))
ax.text(px + 1.05, py + 0.4, "tip load F_n", color="#c0392b", fontsize=9.5)
ax.set_xlim(-2.6, 3.6); ax.set_ylim(R["rf"] - 2.2, ra + 0.8)
ax.set_aspect("equal"); ax.axis("off")
cb = fig.colorbar(tc, ax=ax, fraction=0.04, pad=0.02); cb.set_label("max principal stress  σ₁·b·m / F_t")
ax.set_title("Max principal stress, unit tangential load", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig1_sun_tooth_fe.png", dpi=170); plt.close(fig)

# ---- Figure 2: mesh convergence for three gears
cases = [(15, 0.3, 0.38, "sun 15T, x=+0.30"), (30, -0.3, 0.38, "planet 30T, x=−0.30"), (20, 0.0, 0.38, "reference 20T, x=0")]
hs = [0.05, 0.035, 0.025, 0.018, 0.013, 0.009]
conv = {}
fig, ax = plt.subplots(figsize=(7, 3.8))
for (z, x, rho, lab), c in zip(cases, ["#1d2bd8", "#0f7a3d", "#888"]):
    gR = generate_sector(z, x, rho)
    ys, ns = [], []
    for h in hs:
        r = solve_tooth(z, x, rho, h_fillet=h, gear_R=gR)
        ys.append(r["Y_FE"]); ns.append(r["nel"])
    conv[lab] = dict(h=hs, Y=ys, nel=ns)
    ax.plot(hs, ys, "o-", color=c, label=lab)
ax.invert_xaxis(); ax.set_xlabel("element size at the fillet  h / m"); ax.set_ylabel("root stress factor  Y_FE")
ax.grid(alpha=0.3); ax.legend(frameon=False)
ax.set_title("Mesh convergence: change below 0.5% once h ≤ 0.025 m", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "fig2_mesh_convergence.png", dpi=170); plt.close(fig)
json.dump(conv, open(HERE / "results" / "mesh_convergence.json", "w"), indent=1)
print("sun Y_FE", res["Y_FE"], "ISO", iso_YF_YS(15, 0.3, 0.38)["YFYS"])
for k, v in conv.items():
    print(k, [round(y, 3) for y in v["Y"]], v["nel"])
