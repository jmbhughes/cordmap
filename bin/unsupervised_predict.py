"""Draft thematic maps for expert correction in solarannotator.

    # fit clusters (no labels) and name them from expert maps
    python bin/unsupervised_predict.py fit LABEL_DIR model.npz [--extra-dates dates.txt]
    # draft maps for new dates, most uncertain first
    python bin/unsupervised_predict.py predict model.npz dates.txt OUT_DIR

dates.txt has one ISO datetime per line (2019 onward, when NOAA L2 composites exist). Each draft is
written as OUT_DIR/draft_<time>.fits in solarannotator's format; open it with File > Open and
correct it. OUT_DIR/review_order.csv lists drafts from most to least uncertain.
"""
import argparse, csv, datetime as dt, os, sys
import numpy as np
from astropy.io import fits
from cordmap import suvi
from cordmap.unsupervised import ClusterThematicMapper, THEMES

sys.path.insert(0, os.path.dirname(__file__))
from unsupervised_evaluate import cube_for  # noqa: E402

HEADER_KEYS = ["DATE-OBS", "DATE-BEG", "DATE-END", "WCSNAME", "CTYPE1", "CTYPE2", "CUNIT1", "CUNIT2", "PC1_1", "PC1_2",
               "PC2_1", "PC2_2", "CDELT1", "CDELT2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "DIAM_SUN", "LONPOLE",
               "CROTA", "SOLAR_B0", "DSUN_OBS", "YAW_FLIP", "ECLIPSE"]


def read_dates(path):
    return [dt.datetime.fromisoformat(line.strip()) for line in open(path) if line.strip()]


def write_thmap(path, data, header, extra):
    pri = fits.PrimaryHDU(data=data.astype(np.uint8))
    for k in HEADER_KEYS:
        if k in header:
            pri.header[k] = header[k]
    pri.header["EXPERT"] = ("cordmap-clusters", "unreviewed cluster draft")
    for k, v in extra.items():
        pri.header[k] = v
    items = sorted(THEMES.items())
    table = fits.BinTableHDU.from_columns([
        fits.Column(name="Thematic Map Value", format="B", array=np.array([k for k, _ in items])),
        fits.Column(name="Feature Name", format="22A", array=np.array([v for _, v in items]))])
    fits.HDUList([pri, table]).writeto(path, overwrite=True, checksum=True)


def cmd_fit(a):
    import glob
    paths = sorted(glob.glob(os.path.join(a.label_dir, "*.fits")))
    os.makedirs(a.cache, exist_ok=True)
    cubes, diams, labels = zip(*[cube_for(p, a.cache) for p in paths])
    fit_cubes, fit_radii = list(cubes), [d / 2 for d in diams]
    if a.extra_dates:
        for when in read_dates(a.extra_dates):
            try:
                c, _, r = suvi.l2_cube(when)
            except Exception as e:
                print("skip", when, e)
                continue
            fit_cubes.append(c); fit_radii.append(r)
    m = ClusterThematicMapper().fit(fit_cubes, fit_radii)
    m.name_clusters(cubes, [d / 2 for d in diams], labels)
    m.save(a.model)
    print(f"fit on {len(fit_cubes)} images, named from {len(paths)} expert maps -> {a.model}")


def cmd_predict(a):
    m = ClusterThematicMapper.load(a.model)
    os.makedirs(a.out_dir, exist_ok=True)
    rows = []
    for when in read_dates(a.dates):
        try:
            cube, hdr, radius = suvi.l2_cube(when)
        except Exception as e:
            print("skip", when, e)
            continue
        thmap, unc = m.predict(cube, radius)
        sun = thmap != 1
        score = float(unc[sun].mean())
        name = f"draft_{when:%Y%m%dT%H%M%S}.fits"
        write_thmap(os.path.join(a.out_dir, name), thmap, hdr, {"UNCERT": (round(score, 4), "mean uncertainty on sun")})
        rows.append((score, name, hdr.get("DATE-OBS", when.isoformat()),
                     *[int((thmap == k).sum()) for k in (3, 4, 5, 6, 9)]))
        print(name, round(score, 3), flush=True)
    rows.sort(reverse=True)
    with open(os.path.join(a.out_dir, "review_order.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["uncertainty", "file", "date_obs", "px_bright_region", "px_filament", "px_prominence",
                    "px_coronal_hole", "px_flare"])
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    f = sub.add_parser("fit"); f.add_argument("label_dir"); f.add_argument("model"); f.add_argument("--extra-dates")
    f.add_argument("--cache", default=os.path.join(os.path.expanduser("~"), ".cache", "cordmap", "cubes"))
    f.set_defaults(func=cmd_fit)
    p = sub.add_parser("predict"); p.add_argument("model"); p.add_argument("dates"); p.add_argument("out_dir")
    p.set_defaults(func=cmd_predict)
    a = ap.parse_args(); a.func(a)


if __name__ == "__main__":
    main()
