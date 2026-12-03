# cordmap
⚠️CAUTION: this repo is still under heavy development⚠️

Tools for **CO**mprehensive **R**apid **D**igest maps for space weather.

![example image](example.png)

Above is an example input and output from the fine-tuned Segment Anything Model. 
This is a preliminary result which will be improved. 

## 1. Preparing data

1. Run `bin/download_data.py` to download the data. 
2. Run `bin/prepare_data.py` to clean the data and prepare Zarr archives

## 2. Train
Run `bin/train.py`

## 3. Evaluate
Run `bin/evaluate.py`

## Unsupervised thematic maps

`cordmap.unsupervised` makes thematic maps without training labels, as a more reliable alternative
to NOAA's random forest and as a way to build an expert-corrected training set:

1. **Cluster** (no labels): per-image-normalised log intensity in the six SUVI channels at three
   smoothing scales, k-means with 30 on-disk and 20 near-limb clusters.
2. **Name** each cluster with the theme it overlaps most in whatever expert maps exist.
3. **Correct**: draft maps are written in solarannotator's format, most uncertain first, so an expert
   fixes a draft instead of drawing from scratch. Corrected maps rename the clusters and, once
   there are enough, can fine-tune a supervised model (see `cordmap.surya_features`).

On the 8 available expert maps (2017-2018), with names learned from the other 7 maps for each image,
pooled IoU is:

| Theme | Random forest (thmap) | Clusters |
|---|---|---|
| coronal hole | 0.20 | **0.50** |
| quiet sun | 0.89 | **0.93** |
| limb | 0.32 | **0.63** |
| bright region | **0.51** | 0.43 |
| prominence | **0.32** | 0.00 |
| flare | **0.55** | 0.00 |
| filament | 0.01 | 0.00 |

The random forest may have been trained on these same maps. The clusters miss themes that are too
small to get a cluster of their own; those need expert corrections.

```bash
# reproduce the table (downloads L1b frames and builds composites; NOAA L2 composites start in 2019)
python bin/unsupervised_evaluate.py LABEL_DIR --rf path/to/thmap/thematic_map_random_forest.h5
# fit and name clusters, then draft maps for new dates (one ISO datetime per line)
python bin/unsupervised_predict.py fit LABEL_DIR model.npz --extra-dates dates.txt
python bin/unsupervised_predict.py predict model.npz dates.txt drafts/
```

Open a draft with solarannotator's File > Open, correct it, and save it into LABEL_DIR.
`cordmap.rf_baseline` runs thmap's random forest with numpy only.

## Contact
This is a work in progress. For more information, contact Marcus Hughes at `marcus.hughes@swri.org`. 
