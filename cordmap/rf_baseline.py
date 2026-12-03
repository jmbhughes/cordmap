"""Run NOAA's thmap ProbabilisticConcentricRandomForest (thematic_map_random_forest.h5 in jmbhughes/thmap)
with numpy and h5py only, so it no longer needs deepdish or an old scikit-learn.

Features are the six L2 composite values per pixel, in the order 94, 131, 171, 195, 284, 304.
"""
import h5py, numpy as np
IDX = {'unlabeled':0,'outer_space':1,'bright_region':3,'filament':4,'prominence':5,'coronal_hole':6,'quiet_sun':7,'limb':8,'flare':9}

def _attr_list(g):
    a = dict(g.attrs); n = int(a['TITLE'].decode().split(':')[1])
    return [a[f'i{i}'] for i in range(n)]

class Tree:
    def __init__(self, g):
        nodes = g['nodes'][()]; vals = g['values'][()][:, 0, :]
        self.left = nodes[:, 0].astype(int); self.right = nodes[:, 1].astype(int)
        self.feat = nodes[:, 2].astype(int); self.thr = nodes[:, 3]
        self.p1 = vals[:, 1] / vals.sum(1)
    def proba(self, X):
        node = np.zeros(len(X), int)
        for _ in range(64):
            inner = self.left[node] != -1
            if not inner.any(): break
            n = node[inner]
            go_left = X[inner, self.feat[n]] <= self.thr[n]
            node[inner] = np.where(go_left, self.left[n], self.right[n])
        return self.p1[node]

def load(path):
    f = h5py.File(path)
    layers = [int(x) for x in _attr_list(f['model_layer_mapping'])]
    themes = [x.decode() for x in _attr_list(f['model_theme_mapping'])]
    probs = {k: float(v) for k, v in f['theme_probabilities'].attrs.items() if k not in ('CLASS','TITLE','VERSION')}
    autofill = [x.decode() for x in _attr_list(f['autofill_themes'])]
    radii = [int(x) for x in _attr_list(f['radii'])]
    models = {}
    for i, (L, th) in enumerate(zip(layers, themes)):
        g = f[f'sk_models_/i{i}']
        classes = g['classes_'][()]
        assert list(classes) == [0, 1], classes
        trees = [Tree(g[f'trees/i{j}']) for j in range(len(g['trees']))]
        models.setdefault(L, {})[th] = trees
    return models, probs, autofill, radii

def solar_radius(img304, diam):
    """thmap's refine step: search past the nominal radius for the brightness drop-off."""
    r0 = diam / 2
    yy, xx = np.mgrid[:1280, :1280]; rads = np.hypot(xx - 639.5, yy - 639.5)
    rs = np.linspace(r0, r0 + 50, 15)
    avgs = [np.where(rads <= r, img304, 0).mean() for r in rs]
    d = np.asarray(avgs[:-1]) - np.asarray(avgs[1:])
    return rs[1]  # thmap used np.where(np.amax(d)) which always picks index 1

def classify(cube, diam, rf, return_probs=False):
    """Classify a (1280, 1280, 6) cube. ``diam`` is DIAM_SUN in pixels, ``rf`` is the output of ``load``."""
    models, probs, autofill, radii = rf
    r_in = solar_radius(cube[..., 5], diam)
    yy, xx = np.mgrid[:1280, :1280]; rad = np.hypot(xx - 639.5, yy - 639.5)
    bounds = [0, r_in, radii[1], rad.max()]
    mask = np.zeros(rad.shape, int)
    for i in range(3): mask[(rad > bounds[i]) & (rad <= bounds[i+1])] = i + 1
    out = np.zeros(rad.shape, np.uint8)
    allp = {}
    for L, themes in models.items():
        lm = mask == L; X = cube[lm].astype(float); pmax = np.zeros(lm.sum())
        lab = np.zeros(lm.sum(), np.uint8)
        for th, trees in themes.items():
            p = np.mean([t.proba(X) for t in trees], 0)
            allp[(L, th)] = p
            rep = (p > pmax) & (p > probs[th]); lab[rep] = IDX[th]; pmax[rep] = p[rep]
        lab[lab == 0] = IDX[autofill[L - 1]]
        out[lm] = lab
    return (out, allp, mask) if return_probs else out
