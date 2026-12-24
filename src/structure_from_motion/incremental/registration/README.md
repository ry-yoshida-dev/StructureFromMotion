# registration

## Overview

Growth of a model by one image: its absolute pose by robust P3P on rays, whose inliers join their points at once.

## Components

| Component | Description |
|---|---|
| [parameters.py](parameters.py) | `RegistrationParameters`: P3P method, thresholds, retries, and consensus settings |
| [image_registrar.py](image_registrar.py) | `ImageRegistrar`: absolute pose of an image from its observations of triangulated tracks |
