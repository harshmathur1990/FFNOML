#!/usr/bin/env python3
"""Intensity maps at Doppler offsets from the Hα and Ca II 8542 line centres, and the profiles of four pixels, from a
FFNOInversion synthesis file (outputs/synthesis*.h5 of a forward run with both regions).

For each line, one figure of maps at the offsets (km/s, positive to the red: λ = λ0 (1 + v/c)), each at the
synthesized wavelength nearest to it, and one figure with the four pixels' profiles of both lines, marked on the line
core maps. The pixels are chosen from Hα within ±1.5 Å of the centre: the one whose core intensity (the profile minimum)
is the median (quiet), the brightest core, and the largest blue and red shifts of the absorption centroid (the
velocity weighted by the depth below the window's maximum, which, unlike the minimum, does not stick to the window's
edge in a broad, shifted line).

    python scripts/plot_velocity_maps.py RUN/outputs/synthesis.h5 OUTPUT_DIR [--atmosphere RUN/outputs/forward_atmosphere.h5]

--atmosphere gives the axes in Mm (its x_m, y_m); without it they are in pixels. The intensity is as written: divided
by each region's normalization.
"""

import argparse
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

C_KM_S = 299792.458
# air wavelengths [Å]: the FFNO lines' laboratory centres (FFNOInversion's default line_center = "reference")
LINES = {"Hα": 6562.80, "Ca II 8542": 8542.09}
OFFSETS_KM_S = (-100, -70, -60, -50, -30, -20, -10, 0, 10, 20, 30, 50, 60, 70, 100)
CORE_WINDOW_ANGSTROM = 1.5
# categorical slots 1-4 of the reference palette, in fixed order
PIXEL_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")


def read_axes(path, nx, ny):
    if path is None:
        return np.arange(nx), np.arange(ny), "pixel"
    with h5py.File(path, "r") as h:
        x, y = h["x_m"][...] / 1e6, h["y_m"][...] / 1e6
    if (x.size, y.size) != (nx, ny):
        raise ValueError(f"{path}: x_m, y_m have {x.size} x {y.size} points, the spectra {nx} x {ny}")
    return x - x[0], y - y[0], "Mm"


def line_window(wavelength, centre):
    inside = np.flatnonzero(np.abs(wavelength - centre) <= CORE_WINDOW_ANGSTROM)
    if inside.size < 3:
        raise ValueError(f"the synthesis covers no ±{CORE_WINDOW_ANGSTROM} Å window around {centre} Å")
    return inside


def offset_indices(wavelength, centre):
    """Nearest synthesized wavelength to each offset, and its actual velocity; offsets outside the line's region dropped."""
    region = np.flatnonzero(np.abs(wavelength - centre) <= 0.05 * centre)
    chosen = []
    for v in OFFSETS_KM_S:
        target = centre * (1 + v / C_KM_S)
        i = region[np.argmin(np.abs(wavelength[region] - target))]
        actual = C_KM_S * (wavelength[i] / centre - 1)
        if abs(actual - v) <= 1.0:
            chosen.append((v, i, actual))
        else:
            print(f"{centre} Å: {v:+d} km/s is outside the synthesized region, skipped")
    return chosen


def pick_pixels(core, shift):
    quiet = np.unravel_index(np.argmin(np.abs(core - np.median(core))), core.shape)
    bright = np.unravel_index(np.argmax(core), core.shape)
    blue = np.unravel_index(np.argmin(shift), shift.shape)
    red = np.unravel_index(np.argmax(shift), shift.shape)
    return [("quiet (median Hα core)", quiet), ("brightest Hα core", bright),
            (f"largest Hα blueshift (centroid {shift[blue]:+.0f} km/s)", blue),
            (f"largest Hα redshift (centroid {shift[red]:+.0f} km/s)", red)]


def show_map(axis, image, x, y, unit, title):
    low, high = np.percentile(image, (1, 99))
    shown = axis.imshow(image.T, origin="lower", cmap="gray", vmin=low, vmax=high,
                        extent=(x[0], x[-1], y[0], y[-1]), interpolation="nearest")
    axis.set_title(title, fontsize=9)
    axis.tick_params(labelsize=7)
    return shown


def mark_pixels(axis, pixels, x, y):
    for (label, (i, j)), color in zip(pixels, PIXEL_COLORS):
        axis.plot(x[i], y[j], "o", ms=8, mfc="none", mec=color, mew=2)


def velocity_figure(name, centre, wavelength, slab, x, y, unit, pixels, out):
    chosen = offset_indices(wavelength, centre)
    columns = 5
    rows = -(-len(chosen) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(3.2 * columns, 3.2 * rows), constrained_layout=True,
                                sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for axis, (v, i, actual) in zip(axes, chosen):
        shown = show_map(axis, slab(i), x, y, unit, f"{v:+d} km/s ({wavelength[i]:.3f} Å)")
        figure.colorbar(shown, ax=axis, shrink=0.8).ax.tick_params(labelsize=6)
        if v == 0:
            mark_pixels(axis, pixels, x, y)
    for axis in axes[len(chosen):]:
        axis.set_visible(False)
    for axis in axes[::columns]:
        axis.set_ylabel(f"y [{unit}]", fontsize=8)
    for axis in axes[-columns:]:
        axis.set_xlabel(f"x [{unit}]", fontsize=8)
    figure.suptitle(f"{name}: intensity at Doppler offsets from {centre:.2f} Å (air); circles at 0 km/s: the profile pixels",
                    fontsize=11)
    path = out / f"velocity_maps_{name.replace(' ', '_').replace('α', 'alpha').lower()}.png"
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return path


def profile_figure(lines, wavelength, read_profile, pixels, x, y, unit, out):
    figure, axes = plt.subplots(1, len(lines), figsize=(6.5 * len(lines), 4.6), constrained_layout=True)
    for axis, (name, centre) in zip(np.atleast_1d(axes), lines.items()):
        region = np.flatnonzero(np.abs(wavelength - centre) <= 0.05 * centre)
        velocity = C_KM_S * (wavelength[region] / centre - 1)
        for (label, (i, j)), color in zip(pixels, PIXEL_COLORS):
            axis.plot(velocity, read_profile(i, j)[region], color=color, lw=2,
                      label=f"{label}, ({x[i]:.1f}, {y[j]:.1f}) {unit}")
        for v in OFFSETS_KM_S:
            axis.axvline(v, color="#c3c2b7", lw=0.6, zorder=0)
        axis.set_title(f"{name} ({centre:.2f} Å air)", fontsize=10)
        axis.set_xlabel("Doppler offset [km/s]")
        axis.set_ylabel("I / normalization")
        axis.grid(False)
        axis.legend(fontsize=7, frameon=False)
    figure.suptitle("Profiles of four pixels (thin lines: the map offsets)", fontsize=11)
    path = out / "profiles_selected_pixels.png"
    figure.savefig(path, dpi=130)
    plt.close(figure)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("synthesis")
    parser.add_argument("output_dir")
    parser.add_argument("--atmosphere", help="forward_atmosphere*.h5 of the same run, for the axes in Mm")
    arguments = parser.parse_args()
    out = Path(arguments.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    with h5py.File(arguments.synthesis, "r") as h:
        wavelength = h["wavelength_m"][...] * 1e10
        frame = h.attrs.get("wavelength_frame", b"air")
        frame = frame.decode() if isinstance(frame, bytes) else str(frame)
        if frame != "air":
            raise ValueError(f"wavelengths are {frame}; this script takes the air centres")
        intensity = h["intensity"]          # h5py axes (x, y, wavelength, stokes, time): Julia's (time, stokes, wavelength, y, x)
        nx, ny = intensity.shape[:2]
        slab = lambda index: intensity[:, :, index, 0, 0]  # noqa: E731
        read_profile = lambda i, j: intensity[i, j, :, 0, 0]  # noqa: E731
        x, y, unit = read_axes(arguments.atmosphere, nx, ny)

        halpha = LINES["Hα"]
        window = line_window(wavelength, halpha)
        block = intensity[:, :, window[0]:window[-1] + 1, 0, 0]
        core = block.min(axis=-1)
        depth = block.max(axis=-1, keepdims=True) - block
        velocity = C_KM_S * (wavelength[window] / halpha - 1)
        shift = (depth * velocity).sum(axis=-1) / np.maximum(depth.sum(axis=-1), np.finfo(float).tiny)
        pixels = pick_pixels(core, shift)
        for label, (i, j) in pixels:
            print(f"pixel {label}: x index {i}, y index {j}")

        written = [velocity_figure(name, centre, wavelength, slab, x, y, unit, pixels, out)
                   for name, centre in LINES.items()]
        written.append(profile_figure(LINES, wavelength, read_profile, pixels, x, y, unit, out))
    for path in written:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
