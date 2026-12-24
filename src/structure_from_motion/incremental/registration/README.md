# registration

## Overview

Growth of a model by one image: ranking of the unregistered images by what they see of the model, and their absolute pose by robust P3P on rays.

## Components

| Component | Description |
|---|---|
| [next_view_selector.py](next_view_selector.py) | `NextViewSelector`: interface that scores candidate images and ranks them |
| [next_view_selectors/](next_view_selectors/README.md) | The scores of candidate images |
| [next_view_method.py](next_view_method.py) | `NextViewMethod`: choice of the selector |
| [next_view_parameters.py](next_view_parameters.py) | `NextViewParameters`: the method and its settings |
| [parameters.py](parameters.py) | `RegistrationParameters`: P3P method, thresholds, retries, and consensus settings |
| [image_registrar.py](image_registrar.py) | `ImageRegistrar`: absolute pose of an image from its observations of triangulated tracks |
