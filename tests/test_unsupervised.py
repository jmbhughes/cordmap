import numpy as np
import pytest

from cordmap.unsupervised import ClusterThematicMapper, features, leave_one_out, IMAGE_SIZE
from cordmap import metrics


def synthetic(seed, radius=380.0):
    """A sun with a dark coronal hole (6) and a bright region (3); returns cube and expert-style label."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:IMAGE_SIZE, :IMAGE_SIZE]
    r = np.hypot(xx - 639.5, yy - 639.5) / radius
    base = np.where(r < 1, 1.0, np.exp(-(r - 1) * 8) * 0.3) + 1e-3
    ch = np.hypot(xx - 639.5, yy - (639.5 + 0.6 * radius)) < 0.25 * radius
    br = np.hypot(xx - (639.5 + 0.3 * radius), yy - 639.5) < 0.12 * radius
    img = base * np.where(ch, 0.15, 1.0) * np.where(br, 6.0, 1.0)
    cube = np.stack([img * (1 + 0.05 * rng.standard_normal(img.shape)) for _ in range(6)], -1).astype(np.float32)
    label = np.where(r < 1, 7, 1).astype(np.uint8)
    label[(r >= 0.985) & (r < 1.04)] = 8
    label[ch & (r < 1)] = 6
    label[br] = 3
    return cube, radius, label


@pytest.fixture(scope="module")
def data():
    return [synthetic(s) for s in range(3)]


def test_features_shape(data):
    cube, radius, _ = data[0]
    assert features(cube, radius).shape == (320, 320, 18)
    with pytest.raises(ValueError):
        features(cube[:100], radius)


def test_fit_name_predict_and_roundtrip(data, tmp_path):
    cubes, radii, labels = zip(*data)
    m = ClusterThematicMapper({"disk": 6, "rim": 4}).fit(cubes, radii).name_clusters(cubes, radii, labels)
    thmap, unc = m.predict(cubes[0], radii[0])
    assert thmap.shape == (IMAGE_SIZE, IMAGE_SIZE) and thmap.dtype == np.uint8
    assert unc.min() >= 0 and unc.max() <= 1
    s = metrics.scores(metrics.confusion(thmap, labels[0]))
    assert s["coronal_hole"]["iou"] > 0.7 and s["bright_region"]["iou"] > 0.7 and s["quiet_sun"]["iou"] > 0.9

    path = tmp_path / "m.npz"
    m.save(str(path))
    again = ClusterThematicMapper.load(str(path)).predict(cubes[0], radii[0])[0]
    assert np.array_equal(again, thmap)


def test_leave_one_out(data):
    cubes, radii, labels = zip(*data)
    preds = leave_one_out(cubes, radii, labels, n_clusters={"disk": 6, "rim": 4})
    assert len(preds) == 3 and (preds[1] == 6).any()


def test_metrics_ignore_unlabeled():
    label = np.array([[0, 6], [7, 7]]); pred = np.array([[6, 6], [7, 6]])
    s = metrics.scores(metrics.confusion(pred, label))
    assert s["coronal_hole"]["iou"] == 0.5 and s["quiet_sun"]["iou"] == 0.5
