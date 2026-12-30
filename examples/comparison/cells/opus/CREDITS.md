# The brain and its sections

Computed by `brain.py` from the Allen Mouse Brain Common Coordinate Framework, version 3, in the edition of [BrainGlobe](https://brainglobe.info): Wang et al., [Cell 181, 936 (2020)](https://doi.org/10.1016/j.cell.2020.04.007). Image credit: Allen Institute, [atlas.brain-map.org](https://atlas.brain-map.org).

The atlas is free for research and other noncommercial use with this credit, see the [terms](https://alleninstitute.org/terms-of-use/). The MIT License of this repository does not cover it, so its files are not here. To draw the figure again:

```
curl -LO https://gin.g-node.org/brainglobe/atlases/raw/master/allen_mouse_100um_v1.2.tar.gz
tar xzf allen_mouse_100um_v1.2.tar.gz
pip install tifffile scikit-image
python brain.py allen_mouse_100um_v1.2
python with.py
```

The mouse and the microscope are in [icons/CREDITS.md](icons/CREDITS.md).
