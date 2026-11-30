"""FALC inversion experiments (RH FALC_82 H-alpha and Ca II 8542 as observations): metrics and figures for the report.

Usage (eagle7): source ~/loadnvidia.sh; ~/nvidiaenv/bin/python report_falc.py
Writes figures/report/fig*.png and figures/report/metrics.json. Each run is outputs/CASE (run.log [+ run_resume.log],
inverted_atmosphere.h5, synthesis.h5) with its TOML inversion_CASE.toml; chi2 per line is recomputed from the synthesis
and the observation file the run fitted (sigma 5e-3 in normalized units, unit wavelength weights).
"""
import json
import os

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_results import HERE, INK, MUTED, column, history, toml_file

OUT = os.path.join(HERE, "figures", "report")
LEVELS = [-6, -5, -4, -3, -2, -1, 0]
# label, case, lines fitted, regularize, nodes per variable
RUNS = {
    "ha6_r0":   ("Hα, 6 nodes, reg 0",        "stic_rh_cool_v2",         "Hα",      0.0,  "6/6/4"),
    "ha_r0":    ("Hα, reg 0",                 "stic10_rh_cool",          "Hα",      0.0,  "10"),
    "ha_r001":  ("Hα, reg 0.01",              "stic10_reg001_rh_cool",   "Hα",      0.01, "10"),
    "ha_r01":   ("Hα, reg 0.1",               "stic10_reg01_rh_tol5",    "Hα",      0.1,  "10"),
    "ha_r1":    ("Hα, reg 1",                 "stic10_reg_rh_cool",      "Hα",      1.0,  "10"),
    "ca_r01":   ("Ca 8542, reg 0.1",          "stic10_reg01_ca",         "Ca",      0.1,  "10"),
    "haca_r01": ("Hα + Ca, reg 0.1",          "stic10_reg01_haca",       "Hα+Ca",   0.1,  "10"),
    "core3":    ("Hα + Ca, Hα core ×3, reg 0.1", "stic10_reg01_haca_core3", "Hα+Ca", 0.1, "10"),
}
# fixed hue per run across every figure (identity follows the run, never its position in a figure)
HUE = {"ha6_r0": "#8a8a8a", "ha_r0": "#2a6fdb", "ha_r001": "#1f9e74", "ha_r01": "#c9a227", "ha_r1": "#9b59b6",
       "ca_r01": "#d94f8a", "haca_r01": "#e0663a", "core3": "#111111"}
TRUTH = os.path.join(HERE, "inputs", "truth.h5")
LT_TRUE = h5py.File(TRUTH)["logtau_500"][:]
T_TRUE = column(TRUTH, "temperature"); VT_TRUE = column(TRUTH, "vturb")
CORE = 0.5                                                          # Hα core: 6562.80 +- 0.5 Å


def out(case):
    return os.path.join(HERE, "outputs", case)


def atmosphere(case):
    p = os.path.join(out(case), "inverted_atmosphere.h5")
    lt = column(p, "logtau500")
    return lt, column(p, "temperature"), column(p, "vturb"), column(p, "vz")


def profiles(case):
    """Per line: wavelengths, observed, sigma, synthetic (normalized units)."""
    obs = h5py.File(toml_file(case, "observation_file"))
    w = obs["wavelength_air_angstrom"][:]
    syn = h5py.File(os.path.join(out(case), "synthesis.h5"))["intensity"][2, 2, :, 0, 0]
    o = obs["intensity"][2, 2, :, 0]; s = obs["sigma"][2, 2, :, 0]
    res = {}
    for line, m in (("Hα", w < 7000), ("Ca", w > 7000)):
        if m.any():
            res[line] = (w[m], o[m], s[m], syn[m])
    return res


def last_line(case):
    """Final iteration, termination, data chi2 and regularization from the logs."""
    it = term = None; data = reg = None
    for log in ("run.log", "run_resume.log"):
        p = os.path.join(out(case), log)
        if not os.path.exists(p):
            continue
        for line in open(p):
            if "LBFGS iteration=" in line:
                kv = dict(t.split("=", 1) for t in line.split() if "=" in t)
                it = int(kv["iteration"])                           # older runs log only some of the terms
                data = float(kv.get("data", kv.get("total", "nan"))); reg = float(kv.get("regularization", "nan"))
            if "LBFGS done" in line:
                term = line.split("termination=")[1].split()[0]
    return it, term, data, reg


def metrics(key):
    label, case, lines, regw, nodes = RUNS[key]
    lt, T, vt, vz = atmosphere(case)
    dT = [float(np.interp(l, lt, T) - np.interp(l, LT_TRUE, T_TRUE)) for l in LEVELS]
    grid = np.linspace(-5, 0, 101)
    rms = float(np.sqrt(np.mean((np.interp(grid, lt, T) - np.interp(grid, LT_TRUE, T_TRUE)) ** 2)))
    it, term, data, reg = last_line(case)
    chi = {}
    for line, (w, o, s, y) in profiles(case).items():
        chi[line] = float(np.mean(((y - o) / s) ** 2))
        if line == "Hα":
            m = np.abs(w - 6562.80) <= CORE
            chi["Hα core"] = float(np.mean(((y[m] - o[m]) / s[m]) ** 2))
    return {"label": label, "case": case, "lines": lines, "regularize": regw, "nodes": nodes, "iterations": it,
            "termination": term, "data_chi2_log": data, "regularization_log": reg, "chi2_per_point": chi,
            "dT_K": dict(zip(map(str, LEVELS), [round(v) for v in dT])), "rms_dT_-5_0_K": round(rms),
            "vturb_kms": {str(l): round(float(np.interp(l, lt, vt)) / 1e3, 2) for l in (-5, -3, -1)},
            "max_abs_vz_kms": round(float(np.max(np.abs(vz[(lt >= -8) & (lt <= 1)]))) / 1e3, 2)}


def atmos_panels(ax, keys):
    aT, avt, avz = ax
    aT.plot(LT_TRUE, T_TRUE, color=INK, lw=2.4, alpha=0.35, label="FALC (truth)")
    avt.plot(LT_TRUE, VT_TRUE / 1e3, color=INK, lw=2.4, alpha=0.35, label="FALC (truth)")
    avz.axhline(0, color=INK, lw=2.4, alpha=0.35, label="FALC (truth)")
    for k in keys:
        lt, T, vt, vz = atmosphere(RUNS[k][1])
        kw = dict(color=HUE[k], lw=1.7, label=RUNS[k][0])
        aT.plot(lt, T, **kw); avt.plot(lt, vt / 1e3, **kw); avz.plot(lt, vz / 1e3, **kw)
    for a in ax:
        a.set_xlim(-8, 1); a.set_xlabel("log τ₅₀₀"); a.grid(alpha=0.25)
    aT.set_ylim(2500, 12000); aT.set_ylabel("T [K]"); avt.set_ylabel("v_turb [km/s]"); avz.set_ylabel("v_z [km/s]")
    aT.legend(fontsize=8, frameon=False, loc="upper center")


def profile_panel(a, ares, keys, line):
    shown = False
    for k in keys:
        p = profiles(RUNS[k][1])
        if line not in p:
            continue
        w, o, s, y = p[line]
        if not shown:
            a.plot(w, o, color=INK, lw=2.4, alpha=0.35, label="RH (observed)"); shown = True
        a.plot(w, y, color=HUE[k], lw=1.4, label=RUNS[k][0])
        ares.plot(w, (y - o) / s, color=HUE[k], lw=1.2)
    a.set_title(line if line == "Hα" else "Ca II 8542", fontsize=10); a.set_ylabel("I / normalization"); a.grid(alpha=0.25)
    ares.axhline(0, color=MUTED, lw=1); ares.set_ylabel("(fit − RH) / σ"); ares.set_xlabel("λ air [Å]"); ares.grid(alpha=0.25)
    a.legend(fontsize=7, frameon=False)


def fig_atmos_profiles(keys, lines, name, title):
    ncol = 3
    fig = plt.figure(figsize=(15, 4.2 + 4.6), constrained_layout=True)
    gs = fig.add_gridspec(3, ncol, height_ratios=[1.0, 0.75, 0.35])
    atmos_panels([fig.add_subplot(gs[0, i]) for i in range(3)], keys)
    for i, line in enumerate(lines):
        profile_panel(fig.add_subplot(gs[1, i]), fig.add_subplot(gs[2, i]), keys, line)
    ah = fig.add_subplot(gs[1:, len(lines)])
    for k in keys:
        h = history(RUNS[k][1])
        if len(h):
            ah.semilogy(np.arange(len(h)), h[:, 1], color=HUE[k], lw=1.5, label=RUNS[k][0])
            ah.semilogy(np.arange(len(h)), h[:, 2], color=HUE[k], lw=1, ls="--")
    ah.set_xlabel("accepted iteration"); ah.set_ylabel("data χ² (solid), regularization (dashed)")
    ah.grid(alpha=0.25, which="both"); ah.legend(fontsize=7, frameon=False)
    fig.suptitle(title)
    fig.savefig(os.path.join(OUT, name), dpi=110); plt.close(fig)


def fig_dT(keys, name):
    fig, ax = plt.subplots(figsize=(9, 4.6), constrained_layout=True)
    ax.axhspan(-200, 200, color=MUTED, alpha=0.15, lw=0, label="±200 K")
    ax.axhline(0, color=INK, lw=1)
    grid = np.linspace(-7, 0.5, 301)
    for k in keys:
        lt, T, _, _ = atmosphere(RUNS[k][1])
        ax.plot(grid, np.interp(grid, lt, T) - np.interp(grid, LT_TRUE, T_TRUE), color=HUE[k], lw=1.7, label=RUNS[k][0])
    ax.set_xlim(-7, 0.5); ax.set_ylim(-3500, 5000); ax.set_xlabel("log τ₅₀₀"); ax.set_ylabel("T inverted − FALC [K]")
    ax.grid(alpha=0.25); ax.legend(fontsize=8, frameon=False, ncol=2)
    fig.savefig(os.path.join(OUT, name), dpi=110); plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    m = {k: metrics(k) for k in RUNS}
    json.dump(m, open(os.path.join(OUT, "metrics.json"), "w"), indent=1, ensure_ascii=False)
    for k, v in m.items():
        print(k, v["iterations"], v["termination"], {a: round(b, 3) for a, b in v["chi2_per_point"].items()},
              list(v["dT_K"].values()), "rms", v["rms_dT_-5_0_K"], "vturb", v["vturb_kms"], "|vz|max", v["max_abs_vz_kms"])
    fig_atmos_profiles(["ha6_r0", "ha_r0"], ["Hα"], "fig1_nodes.png", "Hα alone, no regularization: 6 vs 10 nodes")
    fig_atmos_profiles(["ha_r0", "ha_r001", "ha_r01", "ha_r1"], ["Hα"], "fig2_ha_regularization.png",
                       "Hα alone: regularization 0, 0.01, 0.1, 1 (10 nodes)")
    fig_atmos_profiles(["ha_r01", "ca_r01", "haca_r01", "core3"], ["Hα", "Ca"], "fig3_lines.png",
                       "Which lines: Hα alone, Ca 8542 alone, both, both with the Hα core ×3 (regularize 0.1, 10 nodes)")
    fig_dT(["ha_r0", "ha_r01", "ca_r01", "haca_r01", "core3"], "fig4_temperature_error.png")


if __name__ == "__main__":
    main()
