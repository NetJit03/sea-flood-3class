# data/ (not versioned)

Large files are kept on Google Drive (`project.drive_root` in configs/config.yaml) and are
regenerated from code + configs/events.csv.

```
data/
  labels_vector/   downloaded label products (shp/geojson), one folder per aoi_id
  raw/             GEE exports: <aoi_id>_stack.tif (inputs) and <aoi_id>_label.tif
  interim/         normalised rasters, statistics (train-set mean/std per band)
  patches/         256x256 patches as .npz, grouped by split
```
