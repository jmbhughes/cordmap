"""Per-theme IoU and F1 of a thematic map against expert labels (unlabeled pixels ignored)."""
import numpy as np

THEMES = {1: "outer_space", 3: "bright_region", 4: "filament", 5: "prominence",
          6: "coronal_hole", 7: "quiet_sun", 8: "limb", 9: "flare"}


def confusion(pred, label):
    m = np.asarray(label) != 0
    p = np.asarray(pred)[m].astype(int); t = np.asarray(label)[m].astype(int)
    c = np.zeros((10, 10), np.int64)
    np.add.at(c, (t, p), 1)
    return c


def scores(conf):
    out = {}
    for k, name in THEMES.items():
        tp = conf[k, k]; fn = conf[k].sum() - tp; fp = conf[:, k].sum() - tp
        if tp + fn == 0:
            continue
        out[name] = {"iou": tp / max(tp + fp + fn, 1), "f1": 2 * tp / max(2 * tp + fp + fn, 1), "support": int(tp + fn)}
    return out
