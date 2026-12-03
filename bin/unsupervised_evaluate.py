"""Score the cluster mapper (leave-one-image-out naming) and, optionally, thmap's random forest
against expert thematic maps.

    python bin/unsupervised_evaluate.py LABEL_DIR [--rf path/to/thematic_map_random_forest.h5] [--out results.json]

LABEL_DIR holds expert thematic map FITS files (as written by solarannotator). Matching SUVI
composites are built from L1b frames for each map's DATE-BEG..DATE-END window and cached.
"""
import argparse, datetime as dt, glob, json, os
import numpy as np
from astropy.io import fits
from astropy.coordinates import get_body
from astropy.time import Time
import astropy.units as u
from cordmap import suvi, metrics
from cordmap.unsupervised import leave_one_out


def cube_for(path, cache_dir):
    hdr = fits.getheader(path)
    t0 = dt.datetime.fromisoformat(hdr["DATE-BEG"]) - dt.timedelta(seconds=5)
    t1 = dt.datetime.fromisoformat(hdr["DATE-END"]) + dt.timedelta(seconds=5)
    out = os.path.join(cache_dir, f"{t0:%Y%m%dT%H%M}.npz")
    if not os.path.exists(out):
        imgs, diam = [], None
        for ch in suvi.CHANNELS:
            img, h = suvi.composite(ch, t0, t1)
            imgs.append(img.astype(np.float32))
            diam = h.get("DIAM_SUN") or diam
        if not diam:  # 2017 L1b files carry no DIAM_SUN
            diam = 2 * 959.63 / get_body("sun", Time(t0)).distance.to(u.AU).value / 2.5
        np.savez_compressed(out, cube=np.stack(imgs, -1), diam=diam)
    z = np.load(out)
    return z["cube"], float(z["diam"]), fits.getdata(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label_dir")
    ap.add_argument("--rf")
    ap.add_argument("--cache", default=os.path.join(os.path.expanduser("~"), ".cache", "cordmap", "cubes"))
    ap.add_argument("--out", default="unsupervised_results.json")
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    cubes, diams, labels = zip(*[cube_for(p, a.cache) for p in sorted(glob.glob(os.path.join(a.label_dir, "*.fits")))])
    results = {}
    preds = leave_one_out(cubes, [d / 2 for d in diams], labels)
    results["clusters"] = metrics.scores(sum(metrics.confusion(p, l) for p, l in zip(preds, labels)))
    if a.rf:
        from cordmap import rf_baseline
        rf = rf_baseline.load(a.rf)
        conf = sum(metrics.confusion(rf_baseline.classify(c, d, rf), l) for c, d, l in zip(cubes, diams, labels))
        results["random_forest"] = metrics.scores(conf)
    for name, res in results.items():
        print(name, {k: round(v["iou"], 3) for k, v in res.items()})
    json.dump(results, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
