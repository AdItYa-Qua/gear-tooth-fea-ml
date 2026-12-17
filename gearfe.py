"""
Tooth-root stress of an external spur gear tooth by 2D finite elements.

All lengths are normalised by the module (m = 1), face width b = 1 and the
tangential force at the reference circle F_t = 1, so the maximum principal
stress returned is directly the dimensionless root stress factor

    Y_FE = sigma_max * b * m / F_t

which is what ISO 6336-3 calls Y_F * Y_S (form factor x stress-correction
factor) for the same load position.

Geometry: the tooth is *generated*, not drawn. A basic-rack cutter (20 deg,
dedendum 1.25 m, tip radius rho* m) is rolled past the blank; the gear is the
blank minus the union of all cutter positions. This reproduces the involute
flank, the trochoidal root fillet and undercut exactly as a hob or shaper would.
"""
import math
import numpy as np
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
from shapely import affinity
import triangle as tr
import skfem
from skfem import MeshTri, Basis, FacetBasis, ElementTriP2, ElementVector, ElementTriP1, asm, condense, solve
from skfem.models.elasticity import linear_elasticity, lame_parameters
from skfem.helpers import dot, sym_grad

ALPHA = math.radians(20.0)
E_STEEL, NU_STEEL = 210000.0, 0.3


def inv(a):
    return math.tan(a) - a


# --------------------------------------------------------------------------- geometry
def tip_thickness(z, x, alpha=ALPHA):
    """Normal tooth thickness at the tip circle (in modules)."""
    d, db = z, z * math.cos(alpha)
    da = z + 2 + 2 * x
    if da <= db:
        return 0.0
    aa = math.acos(db / da)
    s = math.pi / 2 + 2 * x * math.tan(alpha)
    return da * (s / d + inv(alpha) - inv(aa))


def cutter_tooth(rho, alpha=ALPHA, h_a0=1.25, top=3.0, n_arc=40):
    """Rack-cutter tooth in (u, d): u along the reference line, d = depth towards the gear centre."""
    ta = math.tan(alpha)
    dc = h_a0 - rho
    uc = math.pi / 4 - dc * ta - rho / math.cos(alpha)
    if uc < 0:
        raise ValueError("cutter tip radius too large for this rack")
    right = [(math.pi / 4 + top * ta, -top)]
    for t in np.linspace(alpha, math.pi / 2, n_arc):
        right.append((uc + rho * math.cos(t), dc + rho * math.sin(t)))
    pts = right + [(-u, d) for (u, d) in reversed(right)]
    return pts


def generate_sector(z, x, rho, n_steps=900, rim=3.5):
    """3-tooth sector of a generated gear, centre tooth on the +Y axis.
    Returns (shapely Polygon, dict of radii)."""
    r = z / 2.0
    ra = r + 1.0 + x
    rf = r + x - 1.25
    ri = max(rf - rim, 0.3 * rf)
    cut = cutter_tooth(rho)
    travel = 5.5
    gaps = []
    for phi in np.linspace(-travel / r, travel / r, n_steps):
        c, s = math.cos(phi), math.sin(phi)
        pts = []
        for (u, d) in cut:
            X, Y = u + r * phi, r + x - d
            pts.append((c * X - s * Y, s * X + c * Y))
        gaps.append(Polygon(pts))
    gap0 = unary_union(gaps)
    pitch = 2 * math.pi / z
    allgaps = unary_union([affinity.rotate(gap0, k * pitch, origin=(0, 0), use_radians=True) for k in (-1, 0, 1, 2)])
    a0, a1 = math.pi / 2 - pitch, math.pi / 2 + 2 * pitch          # mid-gap of the outer gaps
    th = np.linspace(a0, a1, 400)
    sector = Polygon(list(zip(ra * np.cos(th), ra * np.sin(th))) + list(zip(ri * np.cos(th[::-1]), ri * np.sin(th[::-1]))))
    gear = sector.difference(allgaps)
    if gear.geom_type != "Polygon":
        gear = max(gear.geoms, key=lambda g: g.area)
    gear = affinity.rotate(gear, -pitch / 2, origin=(0, 0), use_radians=True)  # centre tooth on +Y
    return gear, dict(r=r, ra=ra, rf=rf, ri=ri, pitch=pitch, a0=a0 - pitch / 2, a1=a1 - pitch / 2)


# --------------------------------------------------------------------------- meshing
def _resample(coords, spacing_fn, corner_deg=25.0):
    """Re-space a closed ring by arc length, keeping sharp corners."""
    P = np.asarray(coords)[:-1]
    n = len(P)
    v1 = P - np.roll(P, 1, axis=0)
    v2 = np.roll(P, -1, axis=0) - P
    c = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-15)
    corners = np.where(c < math.cos(math.radians(corner_deg)))[0]
    if len(corners) == 0:
        corners = np.array([0])
    out = []
    for a, b in zip(corners, np.roll(corners, -1)):
        idx = np.arange(a, b + (n if b <= a else 0) + 1) % n
        seg = P[idx]
        sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))]
        L = sl[-1]
        t = 0.0
        while t < L - 1e-12:
            pt = np.array([np.interp(t, sl, seg[:, 0]), np.interp(t, sl, seg[:, 1])])
            out.append(pt)
            h = spacing_fn(pt)
            t += h if L - t > 1.5 * h else max((L - t) / 2, 1e-9) if L - t > h else L
    return np.array(out)


def mesh_sector(gear, R, h_fillet=0.015, h_flank=0.06, h_far=0.3, max_area=0.05):
    rf, ra = R["rf"], R["ra"]

    def spacing(pt):
        rr = math.hypot(*pt)
        ang = math.atan2(pt[1], pt[0]) - math.pi / 2
        near_centre = abs(ang) < 1.35 * R["pitch"] / 2 + 0.02
        if rr < R["ri"] + 1e-6 or not near_centre:
            return h_far if rr < rf - 0.2 else h_flank * 2
        if rr < rf + 1.1:
            return h_fillet
        return h_flank

    ring = np.array(gear.simplify(2e-5).exterior.coords)
    pts = _resample(ring, spacing)
    n = len(pts)
    segs = np.array([[i, (i + 1) % n] for i in range(n)])
    A = tr.triangulate(dict(vertices=pts, segments=segs), f"pq30a{max_area}")
    return MeshTri(A["vertices"].T, A["triangles"].T)


# --------------------------------------------------------------------------- FE solve
def solve_tooth(z, x, rho, h_fillet=0.015, plane="strain", return_fields=False, gear_R=None):
    gear, R = gear_R if gear_R else generate_sector(z, x, rho)
    m = mesh_sector(gear, R, h_fillet=h_fillet)
    e = ElementVector(ElementTriP2())
    ib = Basis(m, e)
    E, nu = E_STEEL, NU_STEEL
    lam, mu = lame_parameters(E, nu)
    if plane == "stress":
        lam = 2 * lam * mu / (lam + 2 * mu)
    K = asm(linear_elasticity(lam, mu), ib)

    # boundary classification
    bf = m.boundary_facets()
    mid = m.p[:, m.facets[:, bf]].mean(axis=1)
    rr = np.hypot(mid[0], mid[1])
    ang = np.arctan2(mid[1], mid[0])
    fixed = bf[(rr < R["ri"] + 1e-6) | (np.abs(ang - R["a0"]) < 1e-3) | (np.abs(ang - R["a1"]) < 1e-3)]
    # load on the right flank of the centre tooth just below the tip corner
    on_right = (mid[0] > 0) & (np.abs(ang - math.pi / 2) < R["pitch"] / 2)
    cand = bf[on_right & (rr > R["ra"] - 0.07) & (rr < R["ra"] - 0.012)]
    if len(cand) == 0:
        raise RuntimeError("no load facets found")
    p0, p1 = m.p[:, m.facets[0, cand]], m.p[:, m.facets[1, cand]]
    t = (p1 - p0)
    t = t / np.linalg.norm(t, axis=0)
    t = t * np.sign((t * t[:, :1]).sum(0))       # orient consistently
    t = t.sum(axis=1); t /= np.linalg.norm(t)
    nrm = np.array([-t[1], t[0]])
    pm = 0.5 * (p0 + p1).mean(axis=1)
    if not gear.contains(Point(*(pm + 0.02 * nrm))):
        nrm = -nrm                                 # inward = into the tooth
    L_load = np.linalg.norm(p1 - p0, axis=0).sum()
    Fn = 1.0 / math.cos(ALPHA)                      # F_t = 1 at the reference circle
    trac = nrm * Fn / L_load
    fb = FacetBasis(m, e, facets=cand)

    @skfem.LinearForm
    def load(v, w):
        return trac[0] * v[0] + trac[1] * v[1]

    f = asm(load, fb)
    D = ib.get_dofs(facets=fixed).all()
    u = solve(*condense(K, f, D=D))

    # stresses: project to continuous P2 scalar fields
    sb = Basis(m, ElementTriP2())

    def sigma_comp(i, j):
        def fn(w):
            eps = sym_grad(w)
            tr_ = eps[0, 0] + eps[1, 1]
            s = 2 * mu * eps + lam * tr_ * np.eye(2)[:, :, None, None]
            return s[i, j]
        return fn

    uh = ib.interpolate(u)
    sxx = sb.project(sigma_comp(0, 0)(uh))
    syy = sb.project(sigma_comp(1, 1)(uh))
    sxy = sb.project(sigma_comp(0, 1)(uh))
    s1 = 0.5 * (sxx + syy) + np.sqrt((0.5 * (sxx - syy)) ** 2 + sxy ** 2)
    s2 = 0.5 * (sxx + syy) - np.sqrt((0.5 * (sxx - syy)) ** 2 + sxy ** 2)

    # tension-side fillet (loaded side, x>0) on the boundary of the centre tooth
    bnodes = sb.get_dofs().all()  # boundary dofs of P2 basis (vertices + edge midpoints)
    xy = sb.doflocs[:, bnodes]
    rb = np.hypot(xy[0], xy[1])
    angb = np.arctan2(xy[1], xy[0]) - math.pi / 2
    zone = (rb < R["rf"] + 1.4) & (rb > R["rf"] - 0.05) & (np.abs(angb) < R["pitch"] * 0.75)
    tens = zone & (xy[0] > 0)
    comp = zone & (xy[0] < 0)
    k = bnodes[tens][np.argmax(s1[bnodes[tens]])]
    out = dict(Y_FE=float(s1[k]), loc=sb.doflocs[:, k].tolist(), r_crit=float(np.hypot(*sb.doflocs[:, k])),
               comp=float(s2[bnodes[comp]].min()), nel=m.t.shape[1], ndof=ib.N)
    if return_fields:
        out.update(mesh=m, s1=s1, sb=sb, u=u, ib=ib, gear=gear, R=R)
    return out


# --------------------------------------------------------------------------- ISO 6336-3 method B (tip load)
def iso_YF_YS(z, x, rho, alpha=ALPHA, h_fP=1.25, s_pr=0.0):
    """Y_Fa and Y_Sa for load at the tip (ISO 6336-3:2006, method B, external spur, m=1)."""
    an = alpha
    E = math.pi / 4 - h_fP * math.tan(an) + s_pr / math.cos(an) - (1 - math.sin(an)) * rho / math.cos(an)
    G = rho - h_fP + x
    H = 2.0 / z * (math.pi / 2 - E) - math.pi / 3
    th = math.pi / 6
    for _ in range(200):
        th = 2 * G / z * math.tan(th) - H
    sFn = z * math.sin(math.pi / 3 - th) + math.sqrt(3) * (G / math.cos(th) - rho)
    rhoF = rho + 2 * G ** 2 / (math.cos(th) * (z * math.cos(th) ** 2 - 2 * G))
    da, db = z + 2 + 2 * x, z * math.cos(an)
    aen = math.acos(db / da)
    ge = (0.5 * math.pi + 2 * x * math.tan(an)) / z + inv(an) - inv(aen)
    aFen = aen - ge
    hFe = 0.5 * ((math.cos(ge) - math.sin(ge) * math.tan(aFen)) * da - z * math.cos(math.pi / 3 - th) - G / math.cos(th) + rho)
    YF = 6 * hFe * math.cos(aFen) / (sFn ** 2 * math.cos(an))
    L = sFn / hFe
    qs = sFn / (2 * rhoF)
    YS = (1.2 + 0.13 * L) * qs ** (1.0 / (1.21 + 2.3 / L))
    return dict(YF=YF, YS=YS, YFYS=YF * YS, sFn=sFn, hFe=hFe, rhoF=rhoF, qs=qs)
