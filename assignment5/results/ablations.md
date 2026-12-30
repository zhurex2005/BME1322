## 4.8.1 Data-scaling curves (macro-F1, seed 0, nested subsets)

| model | 10 % | 25 % | 50 % | 100 % |
|---|---|---|---|---|
| MLP | 0.323 | 0.374 | 0.458 | 0.459 |
| CNN | 0.366 | 0.496 | 0.559 | 0.570 |
| VIT | 0.341 | 0.467 | 0.545 | 0.555 |

- no crossing between 10 % and 100 % in this run.

## 4.8.2 Positional-encoding ablation (ViT, seed 0)

| | macro-F1 | accuracy | balanced acc | AUC | ECE |
|---|---|---|---|---|---|
| with pos-embed | 0.555 | 0.768 | 0.519 | 0.927 | 0.082 |
| pos-embed = 0 | 0.560 | 0.767 | 0.538 | 0.919 | 0.066 |
| delta | +0.005 | -0.001 | | | |

Rollout grid statistics over n=2005 test images (normalised entropy in [0,1], higher = flatter; TV = mean absolute difference between neighbouring cells / range):

| map | entropy | TV |
|---|---|---|
| with pos-embed | 0.864 ± 0.065 | 0.150 ± 0.046 |
| zeroed pos-embed | 0.855 ± 0.073 | 0.148 ± 0.045 |
| ratio | 0.99x | 0.99x |

## 4.8.3 Input-masking probe (CNN, seed 0)

| arm | macro-F1 | accuracy | balanced acc | AUC | mel recall |
|---|---|---|---|---|---|
| control | 0.570 | 0.770 | 0.553 | 0.944 | 0.462 |
| border_only | 0.334 | 0.705 | 0.309 | 0.870 | 0.251 |
| centre_only | 0.528 | 0.767 | 0.526 | 0.933 | 0.466 |
| majority class | 0.115 | 0.669 | 0.143 | 0.500 | -- |
