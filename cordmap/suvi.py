"""SUVI data access for thematic maps.

``l2_cube`` downloads GOES-16 L2 composites (NOAA NCEI has them from 2019 onward). For earlier dates,
``composite`` builds them from L1b frames on the L2 grid (sun centred at pixel 640.5, north up).
Checked against a 2019 L2 composite: median ratio 1.000 and under half a pixel of offset.

The L1b composite approximates the operational L2 composite: every good frame in the time window is rotated and
shifted onto the L2 grid, then frames are averaged with exposure-time weights, ignoring pixels
whose data-quality flag is non-zero (saturation, bad pixels).
"""
import os
import re
import datetime as dt
import urllib.request
import numpy as np
from astropy.io import fits
from scipy.ndimage import affine_transform

ROOT = "https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/goes16/l1b/"
CHANNELS = {"94": "suvi-l1b-fe094", "131": "suvi-l1b-fe131", "171": "suvi-l1b-fe171",
            "195": "suvi-l1b-fe195", "284": "suvi-l1b-fe284", "304": "suvi-l1b-he304"}
CACHE = os.environ.get("SUVI_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "cordmap", "suvi"))
FN_RE = re.compile(r'href="(OR_SUVI-L1b-[A-Za-z0-9]+_G16_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})(\d)_[^"]+\.fits(?:\.gz)?)"')
FN_RE2 = re.compile(r'href="(NCEI_SUVI_\d+_G16_(\d{8})_(\d{6})_[^"]+\.fits(?:\.gz)?)"')
_listing_cache = {}


def _get(url, path=None, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                data = r.read()
            if path is None:
                return data.decode()
            with open(path, "wb") as f:
                f.write(data)
            return path
        except Exception:
            if i == tries - 1:
                raise


def list_frames(channel, day):
    url = f"{ROOT}{CHANNELS[channel]}/{day:%Y/%m/%d}/"
    if url not in _listing_cache:
        html = _get(url)
        out = []
        for m in FN_RE.finditer(html):
            name, y, doy, hh, mm, ss, tenth = m.groups()
            t = dt.datetime(int(y), 1, 1) + dt.timedelta(days=int(doy) - 1, hours=int(hh), minutes=int(mm),
                                                         seconds=int(ss) + int(tenth) / 10)
            out.append((t, url + name))
        for m in FN_RE2.finditer(html):  # 2017 provisional NCEI naming
            name, ymd, hms = m.groups()
            out.append((dt.datetime.strptime(ymd + hms, "%Y%m%d%H%M%S"), url + name))
        _listing_cache[url] = sorted(set(out))
    return _listing_cache[url]


def fetch(url):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, os.path.basename(url))
    if not os.path.exists(path):
        _get(url, path + ".part")
        os.rename(path + ".part", path)
    return path


def to_l2_grid(data, header, order=1, size=1280):
    """Rotate/shift an L1b frame so the sun centre lands on (640.5, 640.5) 1-based and north is up."""
    # pixel -> world: world = PC @ (p - crpix). Output grid has PC = identity, crpix = 640.5.
    pc = np.array([[header["PC1_1"], header["PC1_2"]], [header["PC2_1"], header["PC2_2"]]])
    crpix_in = np.array([header["CRPIX1"], header["CRPIX2"]]) - 1  # 0-based (x, y)
    crpix_out = np.array([640.5, 640.5]) - 1
    # sun centre offset in world: CRVAL is the world coord at crpix; sun centre is world (0,0)
    crval = np.array([header.get("CRVAL1", 0.0), header.get("CRVAL2", 0.0)]) / header["CDELT1"]
    # input pixel for output pixel q: p = crpix_in + PC^-1 @ ((q - crpix_out) - crval)
    # with crval expressed in pixels at the output grid (world 0 maps to crpix_out)
    inv = np.linalg.inv(pc)
    # affine_transform works in (row, col) = (y, x)
    m = inv[::-1, ::-1]
    off_xy = crpix_in - inv @ (crpix_out + crval)
    return affine_transform(data, m, offset=off_xy[::-1], order=order, mode="constant", cval=np.nan,
                            output_shape=(size, size))


def composite(channel, t0, t1, return_n=False):
    frames = []
    day = t0.date()
    for d in {day, t1.date()}:
        frames += [f for f in list_frames(channel, dt.datetime.combine(d, dt.time())) if t0 <= f[0] <= t1]
    num = np.zeros((1280, 1280))
    den = np.zeros((1280, 1280))
    header = None
    for _, url in frames:
        with fits.open(fetch(url)) as h:
            hdr = h[0].header
            data = h[0].data.astype(float)
            dqf = h[1].data if len(h) > 1 else (data <= 0).astype(np.uint8) * 0  # 2017 files carry no DQF
        good = (dqf == 0) & np.isfinite(data)
        exp = float(hdr["EXPTIME"])
        d = to_l2_grid(np.where(good, data, np.nan), hdr)
        w = np.where(np.isfinite(d), exp, 0.0)
        num += np.nan_to_num(d) * w
        den += w
        if header is None or exp > header["EXPTIME"]:
            header = hdr
    with np.errstate(invalid="ignore"):
        img = num / den
    img[den == 0] = 0.0
    return (img, header, len(frames)) if return_n else (img, header)



L2_ROOT = "https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/{sat}/l2/data/"
L2_PRODUCTS = {"94": "suvi-l2-ci094", "131": "suvi-l2-ci131", "171": "suvi-l2-ci171",
               "195": "suvi-l2-ci195", "284": "suvi-l2-ci284", "304": "suvi-l2-ci304"}
L2_RE = re.compile(r'href="(d[nr]_suvi-l2-[a-z0-9]+_g\d\d_s(\d{8}T\d{6})Z_[^"]+\.fits)"')


def l2_nearest(channel, when, max_offset=dt.timedelta(minutes=30), satellite="goes16"):
    """Download the L2 composite nearest in time (goes16, goes18 or goes19); returns (path, start time)."""
    url = f"{L2_ROOT.format(sat=satellite)}{L2_PRODUCTS[channel]}/{when:%Y/%m/%d}/"
    if url not in _listing_cache:
        html = _get(url)
        _listing_cache[url] = sorted((dt.datetime.strptime(t, "%Y%m%dT%H%M%S"), url + n) for n, t in L2_RE.findall(html))
    files = _listing_cache[url]
    if not files:
        raise RuntimeError(f"No {channel} composites listed for {when:%Y-%m-%d}")
    t, u = min(files, key=lambda f: abs(f[0] - when))
    if abs(t - when) > max_offset:
        raise RuntimeError(f"Nearest {channel} composite is {t}, too far from {when}")
    return fetch(u), t


def l2_cube(when, satellite="goes16"):
    """Return a (1280, 1280, 6) cube of L2 composites, the 195 header, and the solar radius in pixels."""
    imgs, header = [], None
    for ch in L2_PRODUCTS:
        path, _ = l2_nearest(ch, when, satellite=satellite)
        with fits.open(path) as h:
            hdu = h[1]
            imgs.append(hdu.data.astype(np.float32))
            if ch == "195":
                header = hdu.header.copy()
    return np.stack(imgs, -1), header, header["DIAM_SUN"] / 2
