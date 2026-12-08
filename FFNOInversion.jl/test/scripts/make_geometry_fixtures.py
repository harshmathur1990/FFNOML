"""Reference values for test/solar_geometry.jl from SunPy frames and astropy.wcs (docs/spherical-geometry §12, Phase 1).

usage: python make_geometry_fixtures.py OUT.h5   (SunPy 7.0.2 and astropy 7.1.0 were used for test/data)

frames/obs<i>  HGS points -> HCC [m] and HPC [arcsec, m] for observers with B0 = ±7.25°, L0 != 0, D = 1 AU and 0.3 AU;
               on-disc lines of sight (Tx, Ty) -> the HGS point where they meet the photosphere (SunPy's near root).
tan/<i>        detector WCS (HPLN-TAN/HPLT-TAN with PCi_j, CROTA2 or CD): pixel -> (Tx, Ty) [deg].
stg/<i>        box WCS (HGLN-STG/HGLT-STG): pixel -> HGS (lon, lat) [deg], including pixels beyond the box and exact
               poles; most with the CD-matrix header of the box, one with a CDELT + PC header (read as FITS defines it).
"""
import sys

import astropy.units as u
import h5py
import numpy as np
import sunpy
from astropy.coordinates import SkyCoord
from astropy.time import Time
from astropy.wcs import WCS
from sunpy.coordinates import frames

RSUN = 6.957e8
AU = 1.495978707e11
TIME = Time("2026-06-01T12:00:00")


def header_attrs(group, header):
    g = group.create_group("header")
    for k, v in header.items():
        g.attrs[k] = v


def world_deg(w, pix):
    w.wcs.set()
    world = np.array(w.wcs_pix2world(pix, 1))
    scale = [u.Unit(str(c)).to(u.deg) for c in w.wcs.cunit]
    return world * np.array(scale)


def frames_group(f):
    observers = [(0.0, 7.25, AU), (0.0, -7.25, AU), (35.0, 3.0, AU), (-50.0, -7.25, 0.3 * AU)]
    lon, lat, dr = np.meshgrid([-80.0, -30.0, 0.0, 20.0, 75.0, 160.0], [-85.0, -40.0, 0.0, 30.0, 89.5],
                               [0.0, 14e6, -1e6, RSUN], indexing="ij")
    lon, lat, r = lon.ravel(), lat.ravel(), RSUN + dr.ravel()
    for i, (l0, b0, d) in enumerate(observers):
        g = f.create_group(f"frames/obs{i}")
        g.attrs.update(lon_deg=l0, lat_deg=b0, distance_m=d)
        obs = SkyCoord(l0 * u.deg, b0 * u.deg, d * u.m, frame=frames.HeliographicStonyhurst, obstime=TIME)
        p = SkyCoord(lon * u.deg, lat * u.deg, r * u.m, frame=frames.HeliographicStonyhurst, obstime=TIME)
        hcc = p.transform_to(frames.Heliocentric(observer=obs, obstime=TIME))
        hpc = p.transform_to(frames.Helioprojective(observer=obs, obstime=TIME))
        g["hgs"] = np.stack([lon, lat, r], axis=1)
        g["hcc"] = np.stack([hcc.cartesian.x.to_value(u.m), hcc.cartesian.y.to_value(u.m),
                             hcc.cartesian.z.to_value(u.m)], axis=1)
        g["hpc"] = np.stack([hpc.Tx.to_value(u.arcsec), hpc.Ty.to_value(u.arcsec), hpc.distance.to_value(u.m)], axis=1)
        # lines of sight within 0.98 of the disc's angular radius, onto the photosphere
        alpha = np.degrees(np.arcsin(RSUN / d)) * 3600
        a, t = np.meshgrid(np.linspace(0, 0.98, 6), np.linspace(0, 2 * np.pi, 9)[:-1], indexing="ij")
        tx, ty = (alpha * a * np.cos(t)).ravel(), (alpha * a * np.sin(t)).ravel()
        los = SkyCoord(tx * u.arcsec, ty * u.arcsec, frame=frames.Helioprojective(observer=obs, obstime=TIME))
        s = los.transform_to(frames.HeliographicStonyhurst(obstime=TIME))
        g["surface_hpc"] = np.stack([tx, ty], axis=1)
        g["surface_hgs"] = np.stack([s.lon.to_value(u.deg), s.lat.to_value(u.deg), s.radius.to_value(u.m)], axis=1)


def tan_group(f):
    base = {"CTYPE1": "HPLN-TAN", "CTYPE2": "HPLT-TAN", "CUNIT1": "arcsec", "CUNIT2": "arcsec"}
    cases = [
        {"CRPIX1": 512.5, "CRPIX2": 480.0, "CRVAL1": -350.0, "CRVAL2": 220.0, "CDELT1": 0.059, "CDELT2": 0.059,
         "PC1_1": np.cos(np.radians(12.3)), "PC1_2": -np.sin(np.radians(12.3)),
         "PC2_1": np.sin(np.radians(12.3)), "PC2_2": np.cos(np.radians(12.3))},
        {"CRPIX1": 100.0, "CRPIX2": 1200.0, "CRVAL1": 880.0, "CRVAL2": -310.0, "CDELT1": 0.044, "CDELT2": 0.05,
         "CROTA2": -37.0},
        {"CRPIX1": 1.0, "CRPIX2": 1.0, "CRVAL1": 20.0, "CRVAL2": 940.0, "CD1_1": 0.037, "CD1_2": 0.011,
         "CD2_1": -0.009, "CD2_2": 0.041},
        {"CRPIX1": 2048.5, "CRPIX2": 2048.5, "CRVAL1": -955.0 / 3600, "CRVAL2": 12.0 / 3600, "CDELT1": 0.5 / 3600,
         "CDELT2": 0.5 / 3600, "CUNIT1": "deg", "CUNIT2": "deg", "CROTA2": 90.0},
    ]
    p1, p2 = np.meshgrid(np.linspace(-200, 2300, 11), np.linspace(-150, 2200, 9), indexing="ij")
    pix = np.stack([p1.ravel(), p2.ravel()], axis=1)
    for i, case in enumerate(cases):
        header = {**base, **case}
        w = WCS(naxis=2)
        _fill(w, header)
        g = f.create_group(f"tan/{i}")
        header_attrs(g, header)
        g["pix"] = pix
        g["world_deg"] = world_deg(w, pix)


def _fill(w, h):
    w.wcs.ctype = [h["CTYPE1"], h["CTYPE2"]]
    w.wcs.cunit = [h["CUNIT1"], h["CUNIT2"]]
    w.wcs.crpix = [h["CRPIX1"], h["CRPIX2"]]
    w.wcs.crval = [h["CRVAL1"], h["CRVAL2"]]
    if "CD1_1" in h:
        w.wcs.cd = [[h["CD1_1"], h["CD1_2"]], [h["CD2_1"], h["CD2_2"]]]
    else:
        w.wcs.cdelt = [h["CDELT1"], h["CDELT2"]]
        if "PC1_1" in h:
            w.wcs.pc = [[h["PC1_1"], h["PC1_2"]], [h["PC2_1"], h["PC2_2"]]]
        elif "CROTA2" in h:
            w.wcs.crota = [0.0, h["CROTA2"]]
    if "LONPOLE" in h:
        w.wcs.lonpole = h["LONPOLE"]


def stg_group(f):
    # (lon, lat, rotation [deg], dx, dy [m]); nx, ny = 64, 48
    cases = [(0.0, 0.0, 0.0, 48e3, 48e3), (20.0, -15.0, 30.0, 48e3, 96e3), (75.0, 10.0, 90.0, 150e3, 50e3),
             (-30.0, 80.0, -135.0, 48e3, 48e3), (45.0, 90.0, 0.0, 48e3, 48e3), (-120.0, -90.0, 30.0, 96e3, 48e3),
             (10.0, 5.0, 30.0, 48e3, 96e3), (10.0, 5.0, -135.0, 144e3, 48e3), (-60.0, -45.0, 0.0, 2e6, 3e6)]
    nx, ny = 64, 48
    p1, p2 = np.meshgrid(np.linspace(-nx, 2 * nx, 13), np.linspace(-ny, 2 * ny, 11), indexing="ij")
    pix = np.stack([p1.ravel(), p2.ravel()], axis=1)
    k = np.degrees(1.0) / RSUN
    for i, (lon, lat, rot, dx, dy) in enumerate(cases):
        c, s = np.cos(np.radians(rot)), np.sin(np.radians(rot))
        header = {"CTYPE1": "HGLN-STG", "CTYPE2": "HGLT-STG", "CUNIT1": "deg", "CUNIT2": "deg",
                  "CRPIX1": (nx + 1) / 2, "CRPIX2": (ny + 1) / 2, "CRVAL1": lon, "CRVAL2": lat, "LONPOLE": 180.0,
                  "CD1_1": k * c * dx, "CD1_2": -k * s * dy, "CD2_1": k * s * dx, "CD2_2": k * c * dy}
        _stg_case(f, i, header, pix, dict(lon_deg=lon, lat_deg=lat, rotation_deg=rot, dx_m=dx, dy_m=dy, nx=nx, ny=ny))
    # CDELT + PC with dx != dy under rotation: FITS scales after rotating, which shears the cells
    lon, lat, rot, dx, dy = 10.0, 5.0, 30.0, 48e3, 96e3
    c, s = np.cos(np.radians(rot)), np.sin(np.radians(rot))
    header = {"CTYPE1": "HGLN-STG", "CTYPE2": "HGLT-STG", "CUNIT1": "deg", "CUNIT2": "deg",
              "CRPIX1": (nx + 1) / 2, "CRPIX2": (ny + 1) / 2, "CRVAL1": lon, "CRVAL2": lat, "LONPOLE": 180.0,
              "CDELT1": k * dx, "CDELT2": k * dy, "PC1_1": c, "PC1_2": -s, "PC2_1": s, "PC2_2": c}
    _stg_case(f, len(cases), header, pix, dict(lon_deg=lon, lat_deg=lat, rotation_deg=rot, dx_m=dx, dy_m=dy, nx=nx,
                                                ny=ny, sheared=1))


def _stg_case(f, i, header, pix, attrs):
    w = WCS(naxis=2)
    _fill(w, header)
    g = f.create_group(f"stg/{i}")
    g.attrs.update(attrs)
    header_attrs(g, header)
    g["pix"] = pix
    g["world_deg"] = world_deg(w, pix)


if __name__ == "__main__":
    with h5py.File(sys.argv[1], "w") as f:
        f.attrs["sunpy"] = sunpy.__version__
        f.attrs["rsun_m"] = RSUN
        frames_group(f)
        tan_group(f)
        stg_group(f)
    print("written", sys.argv[1])
