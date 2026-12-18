"""ed-pattern-indexer: index serial electron-diffraction frames from the unit cell alone.

Sub-packages
------------
indexing      cell-only orientation search and (h, k, l) assignment   (numpy, scipy)
blobs         spots from segmentation masks; centring on the direct beam
simulation    kinematic pattern simulation with precession            (gemmi only for atoms)
segmentation  U-Net / DeepLabV3-ResNet50 spot segmentation            (needs the `seg` extra)

Importing this package pulls in numpy and scipy only.
"""
from .indexing import (UnitCell, cell_from_cif, Indexer, IndexerConfig, Solution,
                       load_blobs, load_results, frame_spots, index_dataset)

__version__ = "0.1.0"

__all__ = ["UnitCell", "cell_from_cif", "Indexer", "IndexerConfig", "Solution",
           "load_blobs", "load_results", "frame_spots", "index_dataset", "__version__"]
