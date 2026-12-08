"""Schematic figures of the spherical viewing geometry (geometry=spherical) for the review of the plan.

Every curve is computed from the plan's formulas; scales are exaggerated where a figure says so.
usage: python make_figures.py [OUTPUT_DIR]
"""
import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyArrowPatch, Rectangle, Circle
from matplotlib.colors import Normalize

out = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "axes.linewidth": 0.8})
# Okabe-Ito
BLUE, ORANGE, GREEN, RED, PURPLE, SKY, YELLOW, GREY = ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7",
                                                       "#56B4E9", "#F0E442", "#777777")


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def arrow(ax, p, q, color="k", lw=1.6, ms=12, style="-|>", ls="-", z=5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, linestyle=ls, zorder=z))


def circle_hits(o, d, r):
    """Parameters t (ascending) where o + t d meets the circle |p| = r (d a unit vector)."""
    b = np.dot(o, d); c = np.dot(o, o) - r * r; disc = b * b - c
    if disc < 0:
        return []
    s = np.sqrt(disc)
    return [-b - s, -b + s]


def caption(fig, text, y=0.01):
    fig.text(0.5, y, text, ha="center", va="bottom", fontsize=10.5, style="italic", wrap=True)


# ---------------------------------------------------------------------------------------------------------------------
# Figure 1: observer, Sun and box
# ---------------------------------------------------------------------------------------------------------------------
def figure1():
    fig, ax = plt.subplots(figsize=(10, 8.6))
    R, rb, rt = 1.0, 0.94, 1.16               # heights exaggerated (about 8x above, 60x below z = 0)
    O = np.array([0.0, 4.6])                   # observer, distance shortened
    th = np.linspace(0, 2 * np.pi, 600)
    ax.fill(R * np.sin(th), R * np.cos(th), color="#FFF3D6", zorder=0)
    ax.plot(R * np.sin(th), R * np.cos(th), color=ORANGE, lw=2.2)
    ax.plot(rt * np.sin(th), rt * np.cos(th), color=PURPLE, lw=1.6, ls="--")
    ax.plot(rb * np.sin(th), rb * np.cos(th), color=GREY, lw=1.2, ls="-.")
    ax.text(0.0, -0.72, "bottom shell (dash-dot)\nr = R − 1 Mm", color=GREY, ha="center", fontsize=10.5)
    ax.text(-1.05, -0.35, "photosphere\nr = R  (z = 0)", color=ORANGE, ha="right", fontsize=10.5)
    ax.text(-1.17, -0.75, "top shell\nr = R + 14 Mm", color=PURPLE, ha="right", fontsize=10.5)
    ax.plot(0, 0, "k+", ms=12, mew=2); ax.text(0.05, -0.12, "C (Sun centre)", fontsize=10.5)
    ax.annotate("", xy=(R * np.sin(-0.5), R * np.cos(-0.5)), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.2))
    ax.text(-0.33, 0.48, "R", color=GREY, fontsize=12)
    # box: radial columns centred 55 degrees from the observer direction, on the left
    ac = -np.radians(38); half = np.radians(9)
    for a in np.linspace(ac - half, ac + half, 9):
        ax.plot([rb * np.sin(a), rt * np.sin(a)], [rb * np.cos(a), rt * np.cos(a)], color=BLUE, lw=1.3, zorder=3)
    aa = np.linspace(ac - half, ac + half, 50)
    for r in (rb, rt):
        ax.plot(r * np.sin(aa), r * np.cos(aa), color=BLUE, lw=1.3, zorder=3)
    cpt = np.array([R * np.sin(ac), R * np.cos(ac)])
    ax.plot(*cpt, "o", color=BLUE, ms=6, zorder=6)
    ax.annotate("box: radial columns\nbox centre c on r = R", xy=cpt, xytext=(-1.95, 0.15), color=BLUE, fontsize=10.5,
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=1))
    ax.plot(*O, "o", color="k", ms=9)
    ax.text(O[0] + 0.08, O[1] + 0.02, "observer O  (distance D ≈ 1 AU)", va="bottom", fontsize=11)
    rays = []
    for target, col, lab in ((np.array([0.0, R]), GREEN, "ray near disc centre"),
                             (np.array([R * np.sin(ac + 0.05), R * np.cos(ac + 0.05)]), RED, "slanted ray into the box")):
        d = (target - O) / np.linalg.norm(target - O); end = O + circle_hits(O, d, rb)[0] * d
        ax.plot([O[0], end[0]], [O[1], end[1]], color=col, lw=1.8, label=lab, zorder=4)
        ax.plot(*end, "s", color=col, ms=5, zorder=6)
    def tangent_ray(b, side):
        phi = np.arcsin(b / O[1]); T = np.array([side * b * np.cos(phi), b * np.sin(phi)])
        return T, (T - O) / np.linalg.norm(T - O)
    # grazing on-disc ray: reaches the photosphere but not the bottom shell; the whole chord is solved
    T, d = tangent_ray(0.97, 1); end = O + circle_hits(O, d, rt)[1] * d
    ax.plot([O[0], end[0]], [O[1], end[1]], color=PURPLE, lw=1.8, label="grazing on-disc ray (whole chord, I = 0 behind)", zorder=4)
    ax.plot(*T, "o", color=PURPLE, ms=4, zorder=6)
    ax.annotate("grazing: misses the bottom shell\nbut is on disc: solved", xy=T, xytext=(1.3, -0.55), color=PURPLE,
                fontsize=10.5, arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1))
    # off-limb ray on the other side: misses the photosphere
    T, d = tangent_ray(1.07, 1); end = O + (circle_hits(O, d, rt)[1] + 0.2) * d
    ax.plot([O[0], end[0]], [O[1], end[1]], color=GREY, lw=1.8, ls=":", label="off-limb ray: masked for now", zorder=4)
    ax.annotate("misses the photosphere:\noff-limb, masked for now", xy=T, xytext=(1.3, 1.05), color=GREY, fontsize=10.5,
                arrowprops=dict(arrowstyle="->", color=GREY, lw=1))
    ax.text(0.12, 3.3, "rays fan out from O,\none per detector pixel", fontsize=10.5)
    ax.set_aspect("equal"); ax.set_xlim(-2.0, 2.6); ax.set_ylim(-2.1, 4.95); ax.axis("off")
    ax.legend(loc="lower left", frameon=False, fontsize=10.5)
    ax.set_title("1. Observer, Sun and box (side view through C and O)", fontsize=13, loc="left")
    caption(fig, "Not to scale: heights exaggerated, box enlarged, observer distance shortened. Rays reaching "
                 "the bottom shell end there (I = S); on-disc rays missing it are solved over the whole chord.")
    save(fig, "fig1_observer_sun_box")


# ---------------------------------------------------------------------------------------------------------------------
# Figure 2: inside the box
# ---------------------------------------------------------------------------------------------------------------------
def figure2():
    fig, ax = plt.subplots(figsize=(10, 7.4))
    R = 22.0                                   # curvature exaggerated
    C = np.array([0.0, -R])
    zmm = np.array([-1, 0, 3.5, 7, 10.5, 14.0]); zu = zmm * 6.0 / 14.0     # heights exaggerated
    ang = np.linspace(-0.27, 0.27, 7)
    th = np.linspace(-0.33, 0.33, 200)
    for z, zm in zip(zu, zmm):
        r = R + z
        col = ORANGE if zm == 0 else (PURPLE if zm == 14 else "#999999")
        ax.plot(C[0] + r * np.sin(th), C[1] + r * np.cos(th), color=col, lw=2.0 if zm in (0, 14) else 1.0)
        ax.text(C[0] + r * np.sin(0.335), C[1] + r * np.cos(0.335) - 0.05, f"z = {zm:g} Mm", color=col, fontsize=9.5,
                ha="left", va="center")
    for a in ang:
        r0, r1 = R + zu[0], R + zu[-1]
        ax.plot([C[0] + r0 * np.sin(a), C[0] + r1 * np.sin(a)], [C[1] + r0 * np.cos(a), C[1] + r1 * np.cos(a)],
                color=BLUE, lw=1.2)
    # spacing annotations
    for z, lab, dy in ((0.0, "dx (defined at z = 0)", -0.55), (zu[-1], "dx (1 + z/R)  at 14 Mm", 0.45)):
        r = R + z; a, b2 = ang[1], ang[2]
        p, q = C + r * np.array([np.sin(a), np.cos(a)]), C + r * np.array([np.sin(b2), np.cos(b2)])
        arrow(ax, p + [0, dy], q + [0, dy], color=BLUE, style="<|-|>", ms=9, lw=1.1)
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + dy + (0.22 if dy > 0 else -0.25), lab, color=BLUE,
                ha="center", va="center", fontsize=10)
    # ray: distant observer to the upper right, n_hat fixed
    nhat = np.array([np.sin(np.radians(52)), np.cos(np.radians(52))]); d = -nhat
    entry_x = 4.2
    # start on the top shell at x = entry_x
    rt = R + zu[-1]; y0 = C[1] + np.sqrt(rt ** 2 - entry_x ** 2); o = np.array([entry_x, y0])
    samples = []
    for z in zu[::-1]:
        hits = circle_hits(o - C, d, R + z)
        ts = [t for t in hits if t >= -1e-9]
        samples.append(o + min(ts) * d)
    samples = np.array(samples)
    far = o - 2.2 * d
    ax.plot([far[0], samples[-1, 0]], [far[1], samples[-1, 1]], color=RED, lw=2.0, zorder=4)
    arrow(ax, far, far + 0.9 * d, color=RED, ms=14)
    ax.text(far[0] + 0.1, far[1] + 0.05, "line of sight\n(from the observer)", color=RED, fontsize=10, va="bottom")
    ax.plot(samples[:, 0], samples[:, 1], "o", color=RED, ms=6, zorder=6)
    ax.annotate("samples: where the ray\ncrosses each shell", xy=samples[2], xytext=(samples[2][0] + 1.4, samples[2][1] + 0.4),
                color=RED, fontsize=10, arrowprops=dict(arrowstyle="->", color=RED, lw=1))
    ax.annotate("ray ends at the bottom shell:\nI = S (boundary)", xy=samples[-1], xytext=(samples[-1][0] - 4.4, samples[-1][1] - 1.2),
                color=RED, fontsize=10, arrowprops=dict(arrowstyle="->", color=RED, lw=1))
    # triads at two samples
    for i, side in ((1, 1), (4, -1)):
        p = samples[i]; rhat = (p - C) / np.linalg.norm(p - C)
        L = 1.3
        arrow(ax, p, p + L * rhat, color=GREEN, lw=1.8)
        arrow(ax, p, p + L * nhat, color=PURPLE, lw=1.8)
        mu = float(np.dot(rhat, nhat))
        ar = np.degrees(np.arctan2(rhat[1], rhat[0])); an = np.degrees(np.arctan2(nhat[1], nhat[0]))
        ax.add_patch(Arc(p, 1.0, 1.0, theta1=min(ar, an), theta2=max(ar, an), color="k", lw=1))
        ax.text(*(p + L * rhat + [0.0, 0.12]), "r̂", color=GREEN, fontsize=13, ha="center")
        ax.text(*(p + L * nhat + [0.05, -0.32]), "n̂", color=PURPLE, fontsize=13, va="center")
        tx, ty = (p[0] + 1.25, p[1] - 0.25) if side > 0 else (p[0] - 2.9, p[1] + 0.35)
        ax.text(tx, ty, f"θ = {np.degrees(np.arccos(mu)):.0f}°\nμ = cos θ = {mu:.2f}", fontsize=10.5, ha="left",
                bbox=dict(boxstyle="round", fc="white", ec="none", alpha=0.9), zorder=8)
    ax.text(1.6, -0.75, "r̂ : local radius (turns along the ray)\nn̂ : toward the observer\n"
                       "μ = n̂·r̂ changes along the ray\nv_los = n̂·v ,  B_los = n̂·B", fontsize=10.5, va="top",
            bbox=dict(boxstyle="round", fc="white", ec="#BBBBBB"))
    ax.set_aspect("equal"); ax.set_xlim(-7.5, 8.2); ax.set_ylim(-2.6, 6.6); ax.axis("off")
    ax.set_title("2. Inside the box: radial columns, curved shells, one ray", fontsize=13, loc="left")
    caption(fig, "Curvature exaggerated (solar radius drawn about 14x too small) so that the column spreading and the "
                 "change of μ along the ray are visible; on the real Sun they are much smaller.")
    save(fig, "fig2_inside_box")


# ---------------------------------------------------------------------------------------------------------------------
# Figure 3: stereographic placement
# ---------------------------------------------------------------------------------------------------------------------
def figure3():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw=dict(width_ratios=[1, 1.15]))
    R = 1.0; th = np.linspace(0, 2 * np.pi, 400)
    a1.plot(R * np.cos(th), R * np.sin(th), color=ORANGE, lw=2)
    a1.plot([-1.7, 1.7], [R, R], color=BLUE, lw=1.6); a1.text(-1.7, R + 0.06, "flat box plane (x, y)\ntangent at c", color=BLUE, va="bottom")
    c = np.array([0, R]); A = np.array([0, -R])
    alpha = np.radians(62); P = np.array([R * np.sin(alpha), R * np.cos(alpha)])
    rho = 2 * R * np.tan(alpha / 2); Q = np.array([rho, R])
    a1.plot([A[0], Q[0]], [A[1], Q[1]], color=GREY, lw=1.2, ls="--")
    a1.plot([0, 0], [-R, R], color=GREY, lw=0.8, ls=":")
    a1.plot([0, P[0]], [0, P[1]], color="k", lw=1)
    for pt, lab, off, col in ((c, "c (box centre)", (-0.25, -0.17), BLUE), (A, "projection point\n(antipode of c)", (0.08, -0.12), "k"),
                               (P, "P on the sphere", (0.07, 0.0), RED), (Q, "(x, y) on the plane", (-0.25, 0.1), BLUE),
                               (np.zeros(2), "C", (-0.13, -0.05), "k")):
        a1.plot(*pt, "o", color=col, ms=6, zorder=5); a1.text(pt[0] + off[0], pt[1] + off[1], lab, color=col, fontsize=10.5)
    a1.add_patch(Arc((0, 0), 0.5, 0.5, theta1=90 - np.degrees(alpha), theta2=90, color="k"))
    a1.text(0.07, 0.3, "α", fontsize=13)
    arrow(a1, (0, R + 0.28), (rho, R + 0.28), color=BLUE, style="<|-|>", ms=9, lw=1.1)
    a1.text(rho / 2, R + 0.36, "ρ = 2R tan(α/2)", ha="center", color=BLUE, fontsize=11)
    a1.set_aspect("equal"); a1.set_xlim(-1.75, 1.95); a1.set_ylim(-1.35, 1.6); a1.axis("off")
    a1.set_title("Side view: stereographic projection about c", fontsize=12, loc="left")
    # right panel: cells shown at their physical size
    n = 9; L = 0.8 * R; edges = np.linspace(-L, L, n + 1); h = edges[1] - edges[0]
    dist = lambda r: 1 - 1 / (1 + r ** 2 / (4 * R ** 2))
    norm = Normalize(0, dist(np.sqrt(2) * L)); cmap = plt.get_cmap("viridis")
    for i in range(n):
        for j in range(n):
            xc, yc = (edges[i] + edges[i + 1]) / 2, (edges[j] + edges[j + 1]) / 2
            r = np.hypot(xc, yc); s = h / (1 + r ** 2 / (4 * R ** 2))
            a2.add_patch(Rectangle((xc - s / 2, yc - s / 2), s, s, fc=cmap(norm(dist(r))), ec="white", lw=0.6))
            a2.add_patch(Rectangle((edges[i], edges[j]), h, h, fc="none", ec="#CCCCCC", lw=0.5, ls=":"))
    for level, lab, col in ((0.01, "1 %: warning", ORANGE), (0.05, "5 %: strong warning", RED)):
        r = 2 * R * np.sqrt(1 / (1 - level) - 1)
        a2.add_patch(Circle((0, 0), r, fc="none", ec=col, lw=2))
        a2.text(r * np.cos(np.radians(215)), r * np.sin(np.radians(215)), lab, ha="center", color=col, fontsize=10.5,
                fontweight="bold", bbox=dict(boxstyle="round", fc="white", ec=col, alpha=0.95), zorder=9)
    a2.plot(0, 0, "o", color=BLUE, ms=6); a2.text(0.02, -0.07, "c", color=BLUE)
    arrow(a2, (-L - 0.12, -L), (-L - 0.12 + 0.35, -L), color="k", ms=10); a2.text(-L + 0.26, -L - 0.03, "x", fontsize=11)
    arrow(a2, (-L - 0.12, -L), (-L - 0.12, -L + 0.35), color="k", ms=10); a2.text(-L - 0.17, -L + 0.38, "y", fontsize=11)
    sm = plt.cm.ScalarMappable(norm=Normalize(0, 100 * norm.vmax), cmap=cmap)
    cb = fig.colorbar(sm, ax=a2, fraction=0.04, pad=0.02); cb.set_label("distortion  1 − 1/(1 + ρ²/4R²)  [%]")
    a2.set_aspect("equal"); a2.set_xlim(-L - 0.25, L + 0.05); a2.set_ylim(-L - 0.1, L + 0.05); a2.axis("off")
    a2.set_title("Box seen from above: each cell drawn at its physical size\n"
                 "(dotted: nominal dx × dy; box exaggerated to ±0.8 R)", fontsize=12, loc="left")
    fig.suptitle("3. Placing the flat box on the sphere (stereographic, FITS WCS STG)", fontsize=13, x=0.02, ha="left")
    caption(fig, "dx, dy are exact at c on the photosphere; away from c, cells are slightly smaller but stay square "
                 "(dx_phys = dx (1 + z/R) / (1 + ρ²/4R²)). A 24 Mm box reaches only 0.015 % at its corners (17 Mm from c).", y=-0.02)
    save(fig, "fig3_stereographic_box")


# ---------------------------------------------------------------------------------------------------------------------
# Figure 4: periodic boundary
# ---------------------------------------------------------------------------------------------------------------------
def figure4():
    fig, ax = plt.subplots(figsize=(11, 5.2))
    Lx = 24.0
    ax.add_patch(Rectangle((0, 0), Lx, 14, fc="#DCEBF7", ec=BLUE, lw=1.5))
    ax.add_patch(Rectangle((Lx, 0), Lx, 14, fc="#F2F2F2", ec=GREY, lw=1.2, ls="--", hatch="//"))
    ax.text(Lx / 2, 14.6, "the box  [0, 24) Mm", ha="center", color=BLUE, fontsize=11.5)
    ax.text(1.5 * Lx, 14.6, "periodic copy (atmosphere repeats)", ha="center", color=GREY, fontsize=11.5)
    x0, z0, x1, z1 = 3.0, 14.0, 31.0, 0.0
    ax.plot([x0 - 2, x1 + 1], [z0 + 1, z1 - 0.5], color=RED, lw=2)
    arrow(ax, (x0 - 2, z0 + 1), (x0 - 0.6, z0 + 0.3), color=RED, ms=14)
    ax.text(x0 - 1.6, z0 + 1.4, "line of sight", color=RED, fontsize=10.5)
    for xs, drop in ((3.0, 0.0), (26.0, 0.0), (31.0, 4.2)):
        zs = z0 + (xs - x0) * (z1 - z0) / (x1 - x0)
        ax.plot(xs, zs, "o", color=RED, ms=7, zorder=5)
        ax.plot([xs, xs], [zs, -2.2 - drop], color=GREY, lw=0.8, ls=":")
        ax.text(xs + (3.5 if drop else 0), -2.6 - drop, f"geometry: x = {xs:g} Mm\n(unwrapped)\natmosphere: x = {xs % Lx:g} Mm", ha="center", va="top",
                fontsize=10, bbox=dict(boxstyle="round", fc="white", ec="#BBBBBB"))
    ax.set_xlim(-3, 50); ax.set_ylim(-12.5, 16.2); ax.set_aspect("equal")
    ax.set_xlabel("x along the box [Mm]  (unwrapped)"); ax.set_ylabel("height z [Mm]")
    ax.set_yticks([0, 7, 14]); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("4. Periodic boundary: only the atmosphere repeats", fontsize=13, loc="left")
    caption(fig, "Positions on the sphere, r̂, n̂, μ and path lengths use the true position along the ray; only the "
                 "lookup of T, v, ne, populations wraps into the box. Pixels whose rays wrap are flagged.", y=-0.06)
    save(fig, "fig4_periodic_boundary")


# ---------------------------------------------------------------------------------------------------------------------
# Figure 5: coordinate frames
# ---------------------------------------------------------------------------------------------------------------------
def figure5():
    fig, ax = plt.subplots(figsize=(14, 5.6))
    def triad(o, axes, title, body, col):
        for (dx, dy), lab in axes:
            arrow(ax, o, (o[0] + dx, o[1] + dy), color=col, lw=1.8, ms=12)
            ax.text(o[0] + 1.12 * dx + (0.05 if dx >= 0 else -0.05), o[1] + 1.12 * dy, lab, color=col, fontsize=11,
                    ha="left" if dx >= 0 else "right", va="center")
        ax.text(o[0], o[1] + 1.55, title, ha="center", fontsize=12, fontweight="bold", color=col)
        ax.text(o[0], o[1] - 1.15, body, ha="center", va="top", fontsize=9.8)
    xs = [1.2, 5.4, 9.4, 13.4]; y = 1.6
    triad((xs[0], y), [((0, 1.0), "Z: solar north pole"), ((0.75, -0.45), "X: lon 0\n(toward Earth)"),
                       ((-0.8, -0.3), "Y")], "HGS",
          "heliographic Stonyhurst\norigin: Sun centre\n(lon, lat, r)\nobserver, box centre c,\nevery sample", BLUE)
    triad((xs[1], y), [((0, 1.0), "Y: projected north"), ((0.9, 0), "X: west"), ((-0.55, -0.55), "Z: to\nobserver")],
          "HCC", "heliocentric Cartesian\norigin: Sun centre\nZ points at the observer\n(intermediate frame)", GREEN)
    triad((xs[2], y), [((0, 1.0), "Ty: north +"), ((0.9, 0), "Tx: west +")], "HPC",
          "helioprojective (observer)\norigin: observer\nangles in arcsec\nTx = atan2(x, D − z)\nTy = asin(y / distance)\n"
          "detector pixels (FITS WCS)", RED)
    triad((xs[3], y), [((0, 1.0), "r̂: radial (up)"), ((0.9, 0.15), "x̂: box x"), ((-0.6, 0.45), "ŷ: box y")],
          "local box frame", "at each column / sample\nx̂ from local west,\nturned by rotation_deg\n"
          "vx, vy, vz and Bx, By, Bz\nare defined here", PURPLE)
    for (a, b), lab in (((xs[0], xs[1]), "rotate by observer\nlon and latitude B0"),
                        ((xs[1], xs[2]), "shift origin\nto the observer"),):
        arrow(ax, (a + 1.25, y + 0.25), (b - 1.0, y + 0.25), color="k", style="<|-|>", ms=11, lw=1.3)
        ax.text((a + b) / 2 + 0.1, y + 0.4, lab, ha="center", va="bottom", fontsize=10)
    ax.annotate("", xy=(xs[3] - 0.2, y + 2.35), xytext=(xs[0] + 0.2, y + 2.35),
                arrowprops=dict(arrowstyle="<|-|>", color=PURPLE, lw=1.3, connectionstyle="arc3,rad=-0.12"))
    ax.text((xs[0] + xs[3]) / 2, y + 3.25, "box (x, y, z)  ↔  HGS :  stereographic projection about c, turned by rotation_deg",
            ha="center", color=PURPLE, fontsize=10.5)
    ax.set_xlim(-0.6, 15.6); ax.set_ylim(-2.2, 5.3); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("5. Coordinate frames (SunPy conventions)", fontsize=13, loc="left")
    caption(fig, "Every ray sample stores both descriptions at once: HPC (where the observer sees it) and HGS / box "
                 "position (where it is on the Sun).", y=-0.02)
    save(fig, "fig5_coordinate_frames")


for f in (figure1, figure2, figure3, figure4, figure5):
    f()
print("written to", out)
