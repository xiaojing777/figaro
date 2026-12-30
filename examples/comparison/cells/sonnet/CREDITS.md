# The brain and its sections

Computed by `atlas.py` from the Allen Mouse Brain Common Coordinate Framework, version 3: Wang et al., [Cell 181, 936 (2020)](https://doi.org/10.1016/j.cell.2020.04.007). Image credit: Allen Institute, [atlas.brain-map.org](https://atlas.brain-map.org).

The atlas is free for research and other noncommercial use with this credit, see the [terms](https://alleninstitute.org/terms-of-use/). The MIT License of this repository does not cover it, so its files are not here. To draw the figure again:

```
curl -LO https://download.alleninstitute.org/informatics-archive/current-release/mouse_ccf/annotation/ccf_2017/annotation_100.nrrd
pip install pandas scikit-image
python atlas.py
python with.py
```

The mouse and the microscope are in [icons/CREDITS.md](icons/CREDITS.md).
