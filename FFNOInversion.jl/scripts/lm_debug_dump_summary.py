#!/usr/bin/env python3
"""Summarize a matrix-free LM debug dump (`[solver] debug_dump`).

usage: lm_debug_dump_summary.py DUMP_DIR [--png OUT_DIR] [--top N]

Per iteration and trial it prints the predicted and actual decrease, their ratio, the data/regularization split, the
share of the data part carried by the top 1% and 10% of columns, the per-variable split of the linear term
-g·delta and the part of it from bound-clipped controls, and the (wavelength, Stokes) points with the largest
predicted-minus-actual data decrease. It saves per-trial maps of the predicted and actual data decrease per column.

The files are written by Julia (column-major): h5py sees every array with its axes reversed, so a map is (y, x), a
profile (Stokes, wavelength), and a variable's slice of a control vector is reshaped with
`reshape(layout shape, order="F")` to (node, x, y).
"""
import argparse
import glob
import os

import h5py
import numpy as np


def text(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def strings(value):
    return [text(v) for v in np.atleast_1d(value)]


def layout(f):
    out = []
    for name in strings(f["layout"].attrs["variables"]):
        a = f["layout"][name].attrs
        offset, count = int(a["offset"]), int(a["count"])
        out.append(dict(name=name, slice=slice(offset, offset + count), shape=tuple(int(s) for s in a["shape"]),
                        lower=float(a["lower_scaled"]), upper=float(a["upper_scaled"])))
    return out


def bounds(variables, n):
    lower, upper = np.empty(n), np.empty(n)
    for v in variables:
        lower[v["slice"]], upper[v["slice"]] = v["lower"], v["upper"]
    return lower, upper


def top_share(values, fraction):
    """Share of sum(values) carried by the largest `fraction` of the entries (by value)."""
    flat = np.sort(values.ravel())[::-1]
    total = flat.sum()
    k = max(1, int(round(fraction * flat.size)))
    return flat[:k].sum() / total if total != 0 else np.nan


def save_maps(path, title, predicted, actual):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    limit = np.nanmax(np.abs(np.concatenate([predicted.ravel(), actual.ravel()]))) or 1.0
    panels = (("predicted data decrease", predicted), ("actual data decrease", actual),
              ("predicted - actual", predicted - actual))
    for ax, (name, values) in zip(axes, panels):
        image = ax.imshow(values, origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="nearest")
        ax.set_title(name)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(image, ax=ax, shrink=0.85)
    fig.suptitle(title)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def summarize(path, png, top):
    with h5py.File(path, "r") as f:
        a = f.attrs
        x, g = f["x"][()], f["gradient"][()]
        variables = layout(f)
        lower, upper = (f["lower"][()], f["upper"][()]) if "lower" in f else bounds(variables, x.size)
        base = f["chi2_base"][()]
        base_profile = f["chi2_base_profile"][()]
        wavelength = f["wavelength_m"][()]
        stokes = strings(a["stokes"])
        print(f"== {os.path.basename(path)}: iteration {int(a['iteration'])} objective {a['objective_before']:.6g} -> "
              f"{a['objective_after']:.6g} (data {a['data_before']:.6g} -> {a['data_after']:.6g}, regularization "
              f"{a['regularization_before']:.6g} -> {a['regularization_after']:.6g}) damping {a['damping']:.3g} "
              f"accepted {bool(a['accepted'])} termination {text(a['termination'])}")
        print(f"   controls {x.size}, active {int(f['active'][()].sum())}, columns {base.size}, solves {int(a['solves'])}")
        for s in sorted((k for k in f if k.startswith("solve_")), key=lambda k: int(k.split("_")[1])):
            sa = f[s].attrs
            raw = f[s]["raw"][()]
            print(f"   {s}: cg_iterations {int(sa['cg_iterations'])} relative_residual {sa['relative_residual']:.3g} "
                  f"reason {text(sa['reason'])} damping {sa['damping']:.3g} |raw|inf {np.abs(raw).max():.4g}")
        for t in sorted((k for k in f if k.startswith("trial_")), key=lambda k: int(k.split("_")[1])):
            ta, group = f[t].attrs, f[t]
            raw = f[f"solve_{int(ta['solve'])}"]["raw"][()]
            unclipped = x + ta["alpha"] * raw
            candidate = np.clip(unclipped, lower, upper)
            delta = candidate - x
            contribution = -g * delta
            clipped = candidate != unclipped
            pred_c = group["linear_map"][()] - group["curvature_map"][()]
            pred_data = pred_c.sum()
            pred_reg = ta["linear_regularization"] - ta["curvature_regularization"]
            print(f"   {t} (solve {int(ta['solve'])}): predicted {ta['predicted']:.6g} actual {ta['actual']:.6g} "
                  f"ratio {ta['ratio']:.4g} accepted {bool(ta['accepted'])} radius {ta['radius']:.4g} alpha {ta['alpha']:.4g} "
                  f"|delta|inf {ta['step']:.4g} clipped {int(ta['clipped'])} jvp {text(ta['jvp'])}")
            print(f"      linear {ta['linear']:.6g} (rebuilt -g.delta {contribution.sum():.6g}; data "
                  f"{group['linear_map'][()].sum():.6g}, regularization {ta['linear_regularization']:.6g})  "
                  f"curvature {ta['curvature']:.6g} (data {group['curvature_map'][()].sum():.6g}, "
                  f"regularization {ta['curvature_regularization']:.6g})")
            line = f"      predicted data {pred_data:.6g} regularization {pred_reg:.6g}"
            evaluated = bool(ta["evaluated"])
            if evaluated:
                act_c = base - group["chi2_trial"][()]
                act_data = act_c.sum()
                line += (f" | actual data {act_data:.6g} regularization {ta['actual_regularization']:.6g} | data ratio "
                         f"{act_data / pred_data if pred_data else np.nan:.4g}")
            print(line)
            order = np.argsort(pred_c.ravel())[::-1]
            for fraction in (0.01, 0.10):
                k = max(1, int(round(fraction * pred_c.size)))
                share = f"      top {fraction:.0%} columns ({k}): of predicted data {top_share(pred_c, fraction):.3f}"
                if evaluated:
                    share += (f", of actual data {top_share(act_c, fraction):.3f}; actual in the top-predicted columns "
                              f"{act_c.ravel()[order[:k]].sum() / act_data if act_data else np.nan:.3f}")
                print(share)
            parts = ", ".join(f"{v['name']} {contribution[v['slice']].sum():.4g}" for v in variables)
            print(f"      linear by variable: {parts}")
            print(f"      clipped controls {int(clipped.sum())}: linear {contribution[clipped].sum():.4g} "
                  f"(unclipped they would give {(-g * (unclipped - x))[clipped].sum():.4g})")
            if evaluated:
                mismatch = (group["linear_profile"][()] - group["curvature_profile"][()]) - \
                           (base_profile - group["chi2_trial_profile"][()])
                points = np.argsort(np.abs(mismatch).ravel())[::-1][:top]
                items = []
                for p in points:
                    s, l = np.unravel_index(p, mismatch.shape)
                    items.append(f"{stokes[s]} {wavelength[l] * 1e9:.4f}nm {mismatch[s, l]:.3g}")
                print(f"      largest predicted-actual (Stokes, wavelength): {'; '.join(items)}")
                if png:
                    name = f"iteration_{int(a['iteration']):04d}_{t}.png"
                    save_maps(os.path.join(png, name), f"iteration {int(a['iteration'])} {t}: predicted {pred_data:.4g}, "
                              f"actual {act_data:.4g} (data)", pred_c, act_c)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dump")
    parser.add_argument("--png", help="directory for the per-trial maps (default: DUMP/summary_png); 'none' skips them")
    parser.add_argument("--top", type=int, default=5, help="(wavelength, Stokes) points listed per trial")
    args = parser.parse_args()
    png = None if args.png == "none" else (args.png or os.path.join(args.dump, "summary_png"))
    if png:
        os.makedirs(png, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.dump, "iteration_*.h5")))
    if not files:
        raise SystemExit(f"no iteration_*.h5 files in {args.dump}")
    for path in files:
        summarize(path, png, args.top)


if __name__ == "__main__":
    main()
