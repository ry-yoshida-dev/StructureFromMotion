# next_view_selectors

## Overview

Scores of the images that may be registered next.

## Components

| Component | Description |
|---|---|
| [visibility_pyramid.py](visibility_pyramid.py) | `VisibilityPyramidNextViewSelector`: number and spread of visible points over a multi-resolution grid, as COLMAP does |
| [visible_point_count.py](visible_point_count.py) | `VisiblePointCountNextViewSelector`: number of visible points |
| [visible_point_ratio.py](visible_point_ratio.py) | `VisiblePointRatioNextViewSelector`: fraction of the image's observations that are visible points |
