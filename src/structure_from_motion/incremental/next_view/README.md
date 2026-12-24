# next_view

## Overview

Ranking of the unregistered, unfiltered images by what they see of the model, best first.

## Components

| Component | Description |
|---|---|
| [selector.py](selector.py) | `NextViewSelector`: interface that scores candidate images and ranks them |
| [selectors/](selectors/README.md) | The scores of candidate images |
| [method.py](method.py) | `NextViewMethod`: choice of the selector |
| [parameters.py](parameters.py) | `NextViewParameters`: the method and its settings |
