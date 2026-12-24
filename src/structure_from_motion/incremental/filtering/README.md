# filtering

## Overview

Checks of the model after adjustment: observations with large reprojection errors and points with small triangulation angles are removed, and images without points or with a bogus camera are deregistered.

## Components

| Component | Description |
|---|---|
| [parameters.py](parameters.py) | `FilterParameters`: error, angle, observation, focal length, and distortion thresholds |
| [observation_filter.py](observation_filter.py) | `ObservationFilter`: removal of failing observations and points |
| [image_filter.py](image_filter.py) | `ImageFilter`: deregistration of failing images |
