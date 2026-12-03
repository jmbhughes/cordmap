"""Unsupervised thematic maps for GOES SUVI.

Pixels are clustered on per-image-normalised log intensities in the six SUVI channels at three
smoothing scales. Clustering uses no labels. Each cluster is then given a theme name from whatever
expert maps exist (or by hand), so the model can be re-named cheaply as experts correct its output.

Typical use::

    mapper = ClusterThematicMapper().fit(cubes, radii)          # unsupervised
    mapper.name_clusters(cubes, radii, labels)                  # needs a few expert maps
    thmap, uncertainty = mapper.predict(cube, radius)
    mapper.save("cluster_mapper.npz")

``cube`` is a (1280, 1280, 6) array of SUVI L2 composites in the order 94, 131, 171, 195, 284, 304,
sun centred and north up. ``radius`` is the solar radius in pixels (DIAM_SUN / 2 from the header).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, median_filter
from sklearn.cluster import MiniBatchKMeans

THEMES = {0: "unlabeled", 1: "outer_space", 3: "bright_region", 4: "filament", 5: "prominence",
          6: "coronal_hole", 7: "quiet_sun", 8: "limb", 9: "flare"}
IMAGE_SIZE = 1280
GRID = 320                      # working grid, IMAGE_SIZE / 4
STEP = IMAGE_SIZE // GRID
CENTER = (IMAGE_SIZE - 1) / 2   # sun centre of an L2 composite, 0-based
REGIONS = {"disk": (0.0, 0.985), "rim": (0.985, 1.3)}   # in solar radii; outside 1.3 R is outer space
DEFAULT_THEME = {"disk": 7, "rim": 1}


def radial_grid(radius: float) -> np.ndarray:
    """Distance from sun centre, in solar radii, of each working-grid cell."""
    yy, xx = np.mgrid[:GRID, :GRID]
    c = (np.arange(GRID) * STEP + STEP / 2 - 0.5)
    return np.hypot(c[xx] - CENTER, c[yy] - CENTER) / radius


def region_masks(radius: float) -> dict:
    r = radial_grid(radius)
    return {name: (r >= lo) & (r < hi) for name, (lo, hi) in REGIONS.items()}


def features(cube: np.ndarray, radius: float) -> np.ndarray:
    """Per-cell features on the working grid: normalised log intensity at 3 smoothing scales (18 values)."""
    if cube.shape != (IMAGE_SIZE, IMAGE_SIZE, 6):
        raise ValueError(f"cube must have shape {(IMAGE_SIZE, IMAGE_SIZE, 6)}, got {cube.shape}")
    c = np.nan_to_num(cube.astype(np.float64)).reshape(GRID, STEP, GRID, STEP, 6).mean((1, 3))
    logc = np.log10(np.clip(c, 1e-4, None))
    disk = radial_grid(radius) < 0.95
    logc = logc - np.median(logc[disk], axis=0)   # removes instrument degradation and calibration drift
    return np.concatenate([logc, gaussian_filter(logc, (2, 2, 0)), gaussian_filter(logc, (6, 6, 0))], axis=-1)


class ClusterThematicMapper:
    def __init__(self, n_clusters: dict | None = None, naming_alpha: float = 0.5, smooth: int = 3, seed: int = 0):
        self.n_clusters = n_clusters or {"disk": 30, "rim": 20}
        self.naming_alpha = naming_alpha
        self.smooth = smooth
        self.seed = seed
        self.centers: dict = {}
        self.mu: dict = {}
        self.sd: dict = {}
        self.names: dict = {}    # region -> array of theme index per cluster
        self.purity: dict = {}   # region -> fraction of labelled pixels in the cluster that agree with its name

    # ---- unsupervised part -------------------------------------------------------------------
    def fit(self, cubes, radii) -> "ClusterThematicMapper":
        feats = [features(c, r) for c, r in zip(cubes, radii)]
        for reg in REGIONS:
            x = np.concatenate([f[region_masks(r)[reg]] for f, r in zip(feats, radii)])
            self.mu[reg], self.sd[reg] = x.mean(0), x.std(0) + 1e-6
            km = MiniBatchKMeans(self.n_clusters[reg], random_state=self.seed, n_init=5, batch_size=4096)
            km.fit((x - self.mu[reg]) / self.sd[reg])
            self.centers[reg] = km.cluster_centers_
            self.names[reg] = np.full(len(km.cluster_centers_), DEFAULT_THEME[reg])
            self.purity[reg] = np.zeros(len(km.cluster_centers_))
        return self

    def assign(self, cube: np.ndarray, radius: float):
        """Cluster index per working-grid cell (-1 outside both regions) and distance to the nearest centre."""
        f = features(cube, radius)
        idx = np.full((GRID, GRID), -1)
        dist = np.zeros((GRID, GRID))
        offset = 0
        for reg, m in region_masks(radius).items():
            z = (f[m] - self.mu[reg]) / self.sd[reg]
            d2 = ((z[:, None, :] - self.centers[reg][None]) ** 2).sum(-1)
            idx[m] = d2.argmin(1) + offset
            dist[m] = np.sqrt(d2.min(1))
            offset += len(self.centers[reg])
        return idx, dist

    # ---- naming from expert maps ---------------------------------------------------------------
    def name_clusters(self, cubes, radii, labels) -> "ClusterThematicMapper":
        """Name each cluster with the theme it overlaps most, down-weighting common themes by prior**alpha."""
        sizes = [len(self.centers[r]) for r in REGIONS]
        counts = np.zeros((sum(sizes), 10))
        for cube, radius, label in zip(cubes, radii, labels):
            idx, _ = self.assign(cube, radius)
            lab = np.asarray(label)[STEP // 2::STEP, STEP // 2::STEP]
            ok = (idx >= 0) & (lab > 0)
            np.add.at(counts, (idx[ok], lab[ok].astype(int)), 1)
        prior = counts.sum(0) + 1.0
        offset = 0
        for reg, n in zip(REGIONS, sizes):
            c = counts[offset:offset + n]
            has = c.sum(1) > 0
            names = np.where(has, np.argmax(c / prior ** self.naming_alpha, axis=1), DEFAULT_THEME[reg])
            self.names[reg] = names
            self.purity[reg] = np.where(has, c[np.arange(n), names] / np.maximum(c.sum(1), 1), 0.0)
            offset += n
        return self

    # ---- prediction ----------------------------------------------------------------------------
    def predict(self, cube: np.ndarray, radius: float):
        """Return a (1280, 1280) uint8 thematic map and a (1280, 1280) uncertainty map in [0, 1]."""
        idx, dist = self.assign(cube, radius)
        names = np.concatenate([self.names[r] for r in REGIONS])
        purity = np.concatenate([self.purity[r] for r in REGIONS])
        out = np.ones((GRID, GRID), np.uint8)
        unc = np.zeros((GRID, GRID))
        inside = idx >= 0
        out[inside] = names[idx[inside]]
        # uncertainty: impure clusters, and cells far from every centre (unlike anything seen in fitting)
        far = np.clip((dist - 3.0) / 3.0, 0, 1)
        unc[inside] = np.maximum(1 - purity[idx[inside]], far[inside])
        if self.smooth:
            out = median_filter(out, self.smooth)
        up = np.ones((STEP, STEP))
        return np.kron(out, up.astype(np.uint8)), np.kron(unc, up)

    # ---- persistence ---------------------------------------------------------------------------
    def save(self, path: str) -> None:
        arrays = {}
        for reg in REGIONS:
            for key in ("centers", "mu", "sd", "names", "purity"):
                arrays[f"{reg}_{key}"] = getattr(self, key)[reg]
        np.savez(path, naming_alpha=self.naming_alpha, smooth=self.smooth, seed=self.seed, **arrays)

    @staticmethod
    def load(path: str) -> "ClusterThematicMapper":
        z = np.load(path)
        m = ClusterThematicMapper({r: len(z[f"{r}_centers"]) for r in REGIONS}, float(z["naming_alpha"]),
                                  int(z["smooth"]), int(z["seed"]))
        for reg in REGIONS:
            for key in ("centers", "mu", "sd", "names", "purity"):
                getattr(m, key)[reg] = z[f"{reg}_{key}"]
        return m


def leave_one_out(cubes, radii, labels, **kwargs):
    """Fit once without labels, then predict each image with names learned from the other images only."""
    base = ClusterThematicMapper(**kwargs).fit(cubes, radii)
    preds = []
    for i in range(len(cubes)):
        others = [j for j in range(len(cubes)) if j != i]
        base.name_clusters([cubes[j] for j in others], [radii[j] for j in others], [labels[j] for j in others])
        preds.append(base.predict(cubes[i], radii[i])[0])
    return preds
