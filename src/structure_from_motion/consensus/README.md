# consensus

## Overview

Settings of robust estimation by SampleConsensus, shared by two-view estimation and image registration.

## Components

| Component | Description |
|---|---|
| [evaluator.py](evaluator.py) | `ConsensusEvaluator`: how hypotheses are scored (MAGSAC++, MSAC, RANSAC, LMedS) |
| [sampling.py](sampling.py) | `ConsensusSampling`: how minimal samples are drawn (PROSAC, uniform) |
| [parameters.py](parameters.py) | `ConsensusParameters`: evaluator, sampling, optimizers, and termination, and the runner they make with a seed |
