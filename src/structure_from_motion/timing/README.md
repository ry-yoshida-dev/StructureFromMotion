# timing

## Overview

Time spent in each stage of the pipeline, without double counting of nested stages.

## Components

| Component | Description |
|---|---|
| [mapping_stage.py](mapping_stage.py) | `MappingStage`: the timed stages |
| [stage_timer.py](stage_timer.py) | `StageTimer`: accumulates the time of each stage |
| [stage_timings.py](stage_timings.py) | `StageTimings`: seconds per stage and in total |
