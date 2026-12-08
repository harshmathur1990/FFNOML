"""The observer of a spherical dataset in heliographic Stonyhurst (docs/spherical-geometry/implementation.md §9).

FFNOInversion reads the observer from a detector's FITS header as HGLN_OBS, HGLT_OBS [deg] and DSUN_OBS [m]. This tool
writes them, with SunPy, from either
  * the header's Carrington observer (CRLN_OBS, CRLT_OBS [deg], DSUN_OBS [m]) at DATE-OBS, or
  * DATE-OBS and where the observer is: the Earth's centre (--observer earth), a named observatory (--observer sst,
    the Swedish 1-m Solar Telescope on La Palma), or a geodetic position (--observer LON_DEG,LAT_DEG,HEIGHT_M).

usage: python observer.py FILE.fits [--hdu N] [--observer earth|sst|LON,LAT,HEIGHT] [--write]
Without --write it only prints the keys. Needs sunpy and astropy (SunPy 7.0.2 and astropy 7.1.0 were used).
"""
import argparse
import sys

import astropy.units as u
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.io import fits
from astropy.time import Time
from sunpy.coordinates import frames, get_earth

OBSERVATORIES = {"sst": EarthLocation.from_geodetic(lon=-17.8806 * u.deg, lat=28.7597 * u.deg, height=2360 * u.m)}


def observer_hgs(header, where):
    """HGS (lon [deg], lat [deg], distance [m]) of the observer of `header`."""
    if "DATE-OBS" not in header:
        sys.exit("the header has no DATE-OBS: the observer's place depends on the time")
    time = Time(header["DATE-OBS"])
    if where is None and "CRLN_OBS" in header and "CRLT_OBS" in header:
        if "DSUN_OBS" not in header:
            sys.exit("the header gives CRLN_OBS and CRLT_OBS but not DSUN_OBS")
        c = SkyCoord(header["CRLN_OBS"] * u.deg, header["CRLT_OBS"] * u.deg, header["DSUN_OBS"] * u.m,
                     frame=frames.HeliographicCarrington(obstime=time, observer="self"))
    elif where in (None, "earth"):
        c = get_earth(time)
    else:
        if where in OBSERVATORIES:
            location = OBSERVATORIES[where]
        else:
            lon, lat, height = (float(x) for x in where.split(","))
            location = EarthLocation.from_geodetic(lon=lon * u.deg, lat=lat * u.deg, height=height * u.m)
        c = SkyCoord(location.get_itrs(time))
    h = c.transform_to(frames.HeliographicStonyhurst(obstime=time))
    return h.lon.to_value(u.deg), h.lat.to_value(u.deg), h.radius.to_value(u.m)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file")
    p.add_argument("--hdu", type=int, default=0, help="the HDU whose header holds the pointing (0-based; FFNOInversion's "
                   "wcs_hdu counts from 1)")
    p.add_argument("--observer", default=None, help="earth, sst, or LON_DEG,LAT_DEG,HEIGHT_M (default: the header's "
                   "Carrington observer, else the Earth's centre)")
    p.add_argument("--write", action="store_true", help="write the keys into the header")
    a = p.parse_args()
    with fits.open(a.file, mode="update" if a.write else "readonly") as f:
        header = f[a.hdu].header
        lon, lat, d = observer_hgs(header, a.observer)
        print(f"HGLN_OBS = {lon:.12f}\nHGLT_OBS = {lat:.12f}\nDSUN_OBS = {d:.6f}")
        if a.write:
            header["HGLN_OBS"] = (lon, "[deg] observer Stonyhurst longitude")
            header["HGLT_OBS"] = (lat, "[deg] observer Stonyhurst latitude")
            header["DSUN_OBS"] = (d, "[m] observer distance from Sun centre")


if __name__ == "__main__":
    main()
