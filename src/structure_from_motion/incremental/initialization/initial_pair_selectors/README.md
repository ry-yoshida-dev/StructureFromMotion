# initial_pair_selectors

## Overview

Orders in which candidate initial pairs are tried.

## Components

| Component | Description |
|---|---|
| [weighted_inliers.py](weighted_inliers.py) | `WeightedInliersInitialPairSelector`: inlier count weighted by the median triangulation angle |
| [most_connected_image.py](most_connected_image.py) | `MostConnectedImageInitialPairSelector`: the best connected image first, then its partners by inliers, as COLMAP did |
