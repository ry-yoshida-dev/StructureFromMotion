# filtering

## Overview

Checks of the model after adjustment: observations with large reprojection errors and points with small triangulation angles are removed.

## Components

| Component | Description |
|---|---|
| [parameters.py](parameters.py) | `FilterParameters`: error and angle thresholds |
| [observation_filter.py](observation_filter.py) | `ObservationFilter`: removal of failing observations and points |
