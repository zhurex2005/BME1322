## 3. Replication check against handout sections 2.4 and 2.5

### 主实验（原始 0-worker 协议）的逐种子核对

以原始 9 次主实验为正式结果；参考值来自课程 `baseline_scores.json` 对应的模型和种子。两项绝对偏差均不超过 0.015 才通过；每个模型必须 3/3 通过。
`PENDING` 表示尚无结果；`INVALID` 表示结果或配置不符合要求。

#### 原始主实验（`<model>_s<seed>`）

**MLP**

| seed | macro-F1 | reference F1 | ΔF1 | accuracy | reference acc | Δacc | status |
|---|---|---|---|---|---|---|---|
| 0 | 0.4587 | 0.4503 | +0.0084 | 0.7501 | 0.7496 | +0.0005 | PASS |
| 1 | 0.4730 | 0.4344 | +0.0386 | 0.7511 | 0.7436 | +0.0075 | FAIL |
| 2 | 0.4634 | 0.4615 | +0.0019 | 0.7506 | 0.7476 | +0.0030 | PASS |

判定：**FAIL**（2/3 通过，3/3 已核对）。

**CNN**

| seed | macro-F1 | reference F1 | ΔF1 | accuracy | reference acc | Δacc | status |
|---|---|---|---|---|---|---|---|
| 0 | 0.5698 | 0.5497 | +0.0201 | 0.7701 | 0.7656 | +0.0045 | FAIL |
| 1 | 0.5905 | 0.5891 | +0.0014 | 0.7746 | 0.7781 | -0.0035 | PASS |
| 2 | 0.5595 | 0.5885 | -0.0290 | 0.7761 | 0.7825 | -0.0064 | FAIL |

判定：**FAIL**（1/3 通过，3/3 已核对）。

**ViT**

| seed | macro-F1 | reference F1 | ΔF1 | accuracy | reference acc | Δacc | status |
|---|---|---|---|---|---|---|---|
| 0 | 0.5546 | 0.5425 | +0.0121 | 0.7681 | 0.7721 | -0.0040 | PASS |
| 1 | 0.5316 | 0.5591 | -0.0275 | 0.7716 | 0.7781 | -0.0065 | FAIL |
| 2 | 0.5507 | 0.5650 | -0.0143 | 0.7805 | 0.7830 | -0.0025 | PASS |

判定：**FAIL**（2/3 通过，3/3 已核对）。

**汇总：** Macro-F1 5/9 通过；Accuracy 9/9 通过；9/9 已核对。

#### 独立诊断对照（4 worker，非主实验）

此处仅记录实际尝试的参考 DataLoader 对照，检验 loader 差异是否能解释偏差。不替换任何原始主实验种子，也不纳入主实验均值、标准差或消融比较。

| run | macro-F1 | reference F1 | ΔF1 | accuracy | reference acc | Δacc | status |
|---|---|---|---|---|---|---|---|
| `ref_mlp_s1` | 0.4810 | 0.4344 | +0.0466 | 0.7566 | 0.7436 | +0.0130 | FAIL |

诊断覆盖：1 组已核对，8 组未运行；未运行的可选对照不计为通过，也不改变原始 9 组的判定。完整状态保存在 `results/replication_check.json`。


## 4. Main results, test split, mean ± sd over seeds 0/1/2

| model | params | accuracy | balanced acc | macro-F1 | AUC (OvR) | AUC (mel) | ECE |
|---|---|---|---|---|---|---|---|
| MLP | 0.671M | 0.751 ± 0.000 | 0.430 ± 0.005 | 0.465 ± 0.006 | 0.918 ± 0.002 | 0.866 ± 0.001 | 0.072 ± 0.003 |
| CNN | 0.647M | 0.774 ± 0.003 | 0.554 ± 0.016 | 0.573 ± 0.013 | 0.941 ± 0.003 | 0.886 ± 0.002 | 0.080 ± 0.002 |
| ViT | 0.544M | 0.773 ± 0.005 | 0.522 ± 0.002 | 0.546 ± 0.010 | 0.931 ± 0.003 | 0.883 ± 0.004 | 0.071 ± 0.009 |
| majority class | -- | 0.669 | 0.143 | 0.115 | 0.500 | 0.500 | -- |

Reference (handout 2.4): MLP 0.449, CNN 0.576, ViT 0.555 macro-F1; AUC (OvR) 0.917 / 0.942 / 0.934.

### Per-class scores (mean of 3 seeds)

`per_class_recall` here is the true recall (diagonal / row sum).  The reference implementation of 2.4 fills that key with `f1_score(average=None)` -- i.e. per-class **F1** -- so the replication comparison below uses F1, and both are reported.

| model | akiec | bcc | bkl | df | mel | nv | vasc |
|---|---|---|---|---|---|---|---|
| MLP recall | 0.308 | 0.579 | 0.417 | 0.072 | 0.294 | 0.935 | 0.402 |
| MLP F1 | 0.350 | 0.554 | 0.479 | 0.127 | 0.354 | 0.879 | 0.511 |
| CNN recall | 0.455 | 0.621 | 0.477 | 0.203 | 0.465 | 0.911 | 0.747 |
| CNN F1 | 0.431 | 0.580 | 0.525 | 0.322 | 0.484 | 0.893 | 0.778 |
| ViT recall | 0.419 | 0.573 | 0.474 | 0.087 | 0.481 | 0.917 | 0.701 |
| ViT F1 | 0.441 | 0.549 | 0.525 | 0.149 | 0.483 | 0.894 | 0.779 |
| ref MLP (F1) | 0.340 | 0.518 | 0.480 | 0.127 | 0.318 | 0.876 | 0.481 |
| ref CNN (F1) | 0.426 | 0.582 | 0.524 | 0.310 | 0.501 | 0.894 | 0.793 |
| ref ViT (F1) | 0.430 | 0.569 | 0.530 | 0.183 | 0.498 | 0.897 | 0.781 |

### 4.8.1 Data-scaling curves (macro-F1, seed 0)

| model | 10 % | 25 % | 50 % | 100 % |
|---|---|---|---|---|
| MLP | 0.323 | 0.374 | 0.458 | 0.459 |
| CNN | 0.366 | 0.496 | 0.559 | 0.570 |
| VIT | 0.341 | 0.467 | 0.545 | 0.555 |

### 4.8.2 Positional-encoding ablation (ViT, seed 0)

| | macro-F1 | accuracy | balanced acc | AUC | ECE |
|---|---|---|---|---|---|
| with pos-embed | 0.555 | 0.768 | 0.519 | 0.927 | 0.082 |
| pos-embed = 0 | 0.560 | 0.767 | 0.538 | 0.919 | 0.066 |
| Δ | +0.005 | -0.001 | | | |

Rollout-grid statistics over all n=2005 test images:

| map | normalised entropy (0 = one cell, 1 = uniform) | total variation |
|---|---|---|
| with pos-embed | 0.864 ± 0.065 | 0.150 ± 0.046 |
| pos-embed = 0 | 0.855 ± 0.073 | 0.148 ± 0.045 |
| ratio | 0.99x | 0.99x |

### 4.8.3 Input-masking probe (CNN, seed 0)

| arm | macro-F1 | accuracy | balanced acc | AUC | mel recall |
|---|---|---|---|---|---|
| control | 0.570 | 0.770 | 0.553 | 0.944 | 0.462 |
| border_only | 0.334 | 0.705 | 0.309 | 0.870 | 0.251 |
| centre_only | 0.528 | 0.767 | 0.526 | 0.933 | 0.466 |
| majority class | 0.115 | 0.669 | 0.143 | 0.500 | -- |

### 4.6.1 Calibration before/after temperature scaling (test split)

| run | T | ECE before | ECE after | NLL before | NLL after | mean conf vs accuracy |
|---|---|---|---|---|---|---|
| cnn_s0 | 0.742 | 0.0799 | 0.0407 | 0.6336 | 0.5900 | 0.704 vs 0.770 |
| cnn_s1 | 0.726 | 0.0773 | 0.0291 | 0.6369 | 0.5921 | 0.701 vs 0.775 |
| cnn_s2 | 0.740 | 0.0816 | 0.0344 | 0.6304 | 0.5884 | 0.706 vs 0.776 |
| mlp_s0 | 0.732 | 0.0725 | 0.0442 | 0.7047 | 0.6649 | 0.681 vs 0.750 |
| mlp_s1 | 0.746 | 0.0755 | 0.0395 | 0.7077 | 0.6696 | 0.681 vs 0.751 |
| mlp_s2 | 0.749 | 0.0684 | 0.0340 | 0.7079 | 0.6704 | 0.682 vs 0.751 |
| vit_s0 | 0.744 | 0.0815 | 0.0334 | 0.6729 | 0.6335 | 0.693 vs 0.768 |
| vit_s1 | 0.798 | 0.0594 | 0.0420 | 0.6459 | 0.6189 | 0.722 vs 0.772 |
| vit_s2 | 0.770 | 0.0713 | 0.0326 | 0.6500 | 0.6155 | 0.711 vs 0.781 |
| **MLP mean** | 0.743 | 0.0721 | 0.0392 | 0.7068 | 0.6683 | |
| **CNN mean** | 0.736 | 0.0796 | 0.0347 | 0.6336 | 0.5902 | |
| **ViT mean** | 0.770 | 0.0707 | 0.0360 | 0.6563 | 0.6226 | |

### 4.6.2 Selective prediction

| run | coverage at ≤10 % error | coverage at ≤5 % error | accuracy at 80 % coverage |
|---|---|---|---|
| cnn_s0 | 0.709 | 0.539 | 0.862 |
| cnn_s1 | 0.699 | 0.561 | 0.862 |
| cnn_s2 | 0.704 | 0.536 | 0.870 |
| mlp_s0 | 0.649 | 0.502 | 0.837 |
| mlp_s1 | 0.654 | 0.499 | 0.836 |
| mlp_s2 | 0.649 | 0.492 | 0.834 |
| vit_s0 | 0.703 | 0.548 | 0.864 |
| vit_s1 | 0.681 | 0.527 | 0.863 |
| vit_s2 | 0.692 | 0.551 | 0.866 |
| **MLP mean** | 0.651 | 0.498 | 0.836 |
| **CNN mean** | 0.704 | 0.545 | 0.865 |
| **ViT mean** | 0.692 | 0.542 | 0.864 |

### 3.2 Derived task: melanoma vs. the rest (same weights)

| run | 7-class macro-F1 | mel AUC | sens @0.5 | spec @0.5 | sens @val-Youden | spec @val-Youden | threshold |
|---|---|---|---|---|---|---|---|
| cnn_s0 | 0.570 | 0.888 | 0.336 | 0.976 | 0.825 | 0.796 | 0.16 |
| cnn_s1 | 0.591 | 0.885 | 0.323 | 0.970 | 0.910 | 0.698 | 0.11 |
| cnn_s2 | 0.559 | 0.883 | 0.300 | 0.978 | 0.883 | 0.711 | 0.11 |
| mlp_s0 | 0.459 | 0.868 | 0.152 | 0.985 | 0.834 | 0.742 | 0.13 |
| mlp_s1 | 0.473 | 0.865 | 0.135 | 0.986 | 0.883 | 0.702 | 0.11 |
| mlp_s2 | 0.463 | 0.865 | 0.152 | 0.981 | 0.776 | 0.772 | 0.14 |
| vit_s0 | 0.555 | 0.878 | 0.309 | 0.978 | 0.843 | 0.731 | 0.15 |
| vit_s1 | 0.532 | 0.888 | 0.381 | 0.966 | 0.798 | 0.800 | 0.17 |
| vit_s2 | 0.551 | 0.884 | 0.318 | 0.974 | 0.865 | 0.722 | 0.12 |

### Compute budget

| run | params | s / epoch | total min | device | throughput (img/s) |
|---|---|---|---|---|---|
| MLP seed 0 | 0.671M | 15.5 | 8.0 | cpu | 8233 |
| CNN seed 0 | 0.647M | 36.2 | 32.3 | cpu | 1477 |
| ViT seed 0 | 0.544M | 44.2 | 27.3 | cpu | 1799 |

