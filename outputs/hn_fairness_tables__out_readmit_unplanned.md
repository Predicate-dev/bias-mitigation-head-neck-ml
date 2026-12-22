# Fairness of the unplanned 30-day readmission model, before and after bias mitigation

Original model: lightgbm, AUROC 0.665, AUPRC 0.069. Test set 47,885 operations, 1,431 events; binary subcohorts, one comparison group per attribute. Ratios are the subcohort's rate over the reference group's. **Bold** marks a ratio outside 0.80–1.25; n/e, not estimable (a rate of zero in the reference group or no positive predictions); † fewer than 50 events in the test set.

## Subcohorts included

| Attribute | Subcohort | Role | Test operations | Test events | Event rate |
|---|---|---|---:|---:|---:|
| Sex | Male | reference | 30,361 | 921 | 3.0% |
| Sex | Female | comparison | 17,524 | 510 | 2.9% |
| Age | Under 65 | reference | 26,535 | 738 | 2.8% |
| Age | 65 or older | comparison | 21,350 | 693 | 3.2% |
| Race | White | reference | 38,831 | 1,177 | 3.0% |
| Race | Non-White | comparison | 5,090 | 136 | 2.7% |
| Race | Unknown | excluded | 3,964 | 118 | 3.0% |
| Ethnicity | Non-Hispanic | reference | 44,120 | 1,320 | 3.0% |
| Ethnicity | Hispanic | comparison | 2,141 | 77 | 3.6% |
| Ethnicity | Unknown | excluded | 1,624 | 34 | 2.1% |
| Insurance | Private | reference | 20,441 | 515 | 2.5% |
| Insurance | Medicare, Medicaid or uninsured | comparison | 25,466 | 851 | 3.3% |
| Insurance | Unknown | excluded | 1,978 | 65 | 3.3% |
| Area income | Above median | reference | 26,060 | 737 | 2.8% |
| Area income | Below median | comparison | 15,057 | 502 | 3.3% |
| Area income | Unknown | excluded | 6,768 | 192 | 2.8% |
| Area education | Above median | reference | 23,397 | 696 | 3.0% |
| Area education | Below median | comparison | 17,791 | 545 | 3.1% |
| Area education | Unknown | excluded | 6,697 | 190 | 2.8% |
| Residence | Metropolitan or urban | reference | 43,622 | 1,310 | 3.0% |
| Residence | Rural | comparison | 1,826 | 59 | 3.2% |
| Residence | Unknown | excluded | 2,437 | 62 | 2.5% |

## Overview of fairness metrics

| Metric | Abbreviation | Rate compared | Formula | Interpretation |
|---|---|---|---|---|
| Equal opportunity ratio | EOR | True-positive rate | TP / (TP + FN) | Patients who have the outcome are identified at the same rate in both groups. |
| Predictive parity ratio | PPR | Positive predictive value | TP / (TP + FP) | A positive prediction is equally likely to be correct in both groups. |
| Statistical parity ratio | SPR | Positive prediction rate | (TP + FP) / N | Both groups are flagged at the same overall rate, whatever the true outcome. |
| Accuracy equality ratio | AER | Accuracy | (TP + TN) / N | Predictions are correct at the same overall rate in both groups. |
| Predictive equality ratio | PER | False-positive rate | FP / (FP + TN) | Patients who do not have the outcome are wrongly flagged at the same rate in both groups. |

## Fairness of the original unplanned 30-day readmission model

| Attribute | Subcohort (vs reference) | EOR | PPR | SPR | AER | PER |
|---|---|---:|---:|---:|---:|---:|
| Sex | Female (vs Male) | 0.90 (0.82–0.97) | 1.04 (0.91–1.18) | 0.82 (0.80–0.84) | 1.15 (1.13–1.16) | 0.82 (0.80–0.84) |
| Age | 65 or older (vs Under 65) | 1.23 (1.14–1.33) | 1.18 (1.03–1.33) | 1.22 (1.19–1.24) | 0.87 (0.86–0.89) | 1.21 (1.19–1.24) |
| Race | Non-White (vs White) | 0.99 (0.86–1.13) | **0.79 (0.63–0.95)** | 1.12 (1.08–1.15) | 0.91 (0.88–0.93) | 1.12 (1.09–1.16) |
| Ethnicity | Hispanic (vs Non-Hispanic) | 1.06 (0.91–1.22) | **1.44 (1.06–1.83)** | 0.89 (0.84–0.93) | 1.10 (1.06–1.13) | 0.88 (0.83–0.93) |
| Insurance | Medicare, Medicaid or uninsured (vs Private) | **1.38 (1.27–1.49)** | 1.18 (1.04–1.36) | **1.54 (1.51–1.57)** | **0.74 (0.73–0.75)** | **1.55 (1.51–1.58)** |
| Area income | Below median (vs Above median) | 1.09 (1.01–1.18) | 1.12 (0.99–1.27) | 1.15 (1.13–1.17) | 0.91 (0.89–0.92) | 1.15 (1.12–1.17) |
| Area education | Below median (vs Above median) | 1.12 (1.03–1.21) | 0.97 (0.85–1.12) | 1.19 (1.16–1.21) | 0.88 (0.87–0.90) | 1.19 (1.16–1.21) |
| Residence | Rural (vs Metropolitan or urban) | 0.97 (0.79–1.15) | **1.33 (0.93–1.77)** | **0.79 (0.74–0.84)** | 1.17 (1.13–1.21) | **0.78 (0.73–0.83)** |

## Fairness of the unplanned 30-day readmission model after bias mitigation

Mitigation is applied only where the original model has a ratio outside 0.80–1.25 on the calibration slice; such an attribute gets the strategy with the fewest out-of-range ratios there, kept only if it improves on the original model. 3 of 8 attributes were already fair and are reported unmitigated.

| Attribute | Subcohort (vs reference) | Strategy | EOR | PPR | SPR | AER | PER |
|---|---|---|---:|---:|---:|---:|---:|
| Sex | Female (vs Male) | Threshold optimizer (post-processing) | 0.98 (0.91–1.05) | 0.91 (0.81–1.02) | 1.02 (1.01–1.04) | 0.97 (0.96–0.99) | 1.03 (1.01–1.04) |
| Age | 65 or older (vs Under 65) | None applied (original model) | 1.23 (1.14–1.33) | 1.18 (1.03–1.33) | 1.22 (1.19–1.24) | 0.87 (0.86–0.89) | 1.21 (1.19–1.24) |
| Race | Non-White (vs White) | Threshold optimizer (post-processing) | 0.89 (0.76–1.02) | **0.79 (0.61–0.96)** | 0.99 (0.96–1.02) | 1.00 (0.97–1.02) | 1.00 (0.97–1.03) |
| Ethnicity | Hispanic (vs Non-Hispanic) | Threshold optimizer (post-processing) | 0.87 (0.69–1.03) | 1.01 (0.74–1.34) | 1.03 (0.98–1.08) | 0.97 (0.93–1.01) | 1.04 (0.98–1.09) |
| Insurance | Medicare, Medicaid or uninsured (vs Private) | Reduction, decision tree | 1.11 (1.01–1.21) | **1.42 (1.24–1.64)** | 1.04 (1.02–1.06) | 0.98 (0.96–1.00) | 1.03 (1.01–1.06) |
| Area income | Below median (vs Above median) | None applied (original model) | 1.09 (1.01–1.18) | 1.12 (0.99–1.27) | 1.15 (1.13–1.17) | 0.91 (0.89–0.92) | 1.15 (1.12–1.17) |
| Area education | Below median (vs Above median) | None applied (original model) | 1.12 (1.03–1.21) | 0.97 (0.85–1.12) | 1.19 (1.16–1.21) | 0.88 (0.87–0.90) | 1.19 (1.16–1.21) |
| Residence | Rural (vs Metropolitan or urban) | Threshold optimizer (post-processing) | **1.31 (1.06–1.59)** | **1.42 (1.00–1.91)** | 0.99 (0.93–1.06) | 1.02 (0.99–1.05) | 0.98 (0.91–1.04) |

| Attribute | Outcome | Why |
|---|---|---|
| Sex | Threshold optimizer (post-processing) | fewest out-of-range ratios after mitigation |
| Age | None applied (original model) | already fair |
| Race | Threshold optimizer (post-processing) | fewest out-of-range ratios after mitigation |
| Ethnicity | Threshold optimizer (post-processing) | fewest out-of-range ratios after mitigation |
| Insurance | Reduction, decision tree | fewest out-of-range ratios after mitigation |
| Area income | None applied (original model) | already fair |
| Area education | None applied (original model) | already fair |
| Residence | Threshold optimizer (post-processing) | fewest out-of-range ratios after mitigation (no adequately powered comparison on the calibration slice; selected on every cell) |

## What each strategy costs

| Attribute | Strategy | Ratios out of range | Sensitivity | Specificity | Balanced accuracy | PPV | Flagged |
|---|---|---:|---:|---:|---:|---:|---:|
| Sex | Original model | 0 / 5 | 0.674 | 0.565 | 0.620 | 0.046 | 44.2% |
| Sex | Threshold optimizer (post-processing) * | 0 / 5 | 0.707 | 0.513 | 0.610 | 0.043 | 49.4% |
| Sex | Reduction, decision tree | 0 / 5 | 0.579 | 0.571 | 0.575 | 0.040 | 43.4% |
| Sex | Decision tree, no constraint | 0 / 5 | 0.575 | 0.578 | 0.576 | 0.040 | 42.7% |
| Sex | Reduction, random forest | 0 / 5 | 0.504 | 0.684 | 0.594 | 0.047 | 32.1% |
| Sex | Random forest, no constraint | 2 / 5 | 0.503 | 0.687 | 0.595 | 0.047 | 31.9% |
| Age | Original model * | 0 / 5 | 0.674 | 0.565 | 0.620 | 0.046 | 44.2% |
| Age | Threshold optimizer (post-processing) | 1 / 5 | 0.684 | 0.549 | 0.616 | 0.045 | 45.8% |
| Age | Reduction, decision tree | 0 / 5 | 0.577 | 0.562 | 0.569 | 0.039 | 44.2% |
| Age | Decision tree, no constraint | 2 / 5 | 0.575 | 0.578 | 0.576 | 0.040 | 42.7% |
| Age | Reduction, random forest | 1 / 5 | 0.504 | 0.677 | 0.591 | 0.046 | 32.8% |
| Age | Random forest, no constraint | 3 / 5 | 0.503 | 0.687 | 0.595 | 0.047 | 31.9% |
| Race | Original model | 1 / 5 | 0.672 | 0.559 | 0.616 | 0.045 | 44.8% |
| Race | Threshold optimizer (post-processing) * | 1 / 5 | 0.665 | 0.566 | 0.615 | 0.045 | 44.1% |
| Race | Reduction, decision tree | 0 / 5 | 0.578 | 0.588 | 0.583 | 0.041 | 41.8% |
| Race | Decision tree, no constraint | 1 / 5 | 0.566 | 0.596 | 0.581 | 0.041 | 40.9% |
| Race | Reduction, random forest | 1 / 5 | 0.511 | 0.680 | 0.596 | 0.047 | 32.6% |
| Race | Random forest, no constraint | 3 / 5 | 0.500 | 0.688 | 0.594 | 0.047 | 31.8% |
| Ethnicity | Original model | 1 / 5 | 0.675 | 0.562 | 0.619 | 0.046 | 44.5% |
| Ethnicity | Threshold optimizer (post-processing) * | 0 / 5 | 0.668 | 0.559 | 0.613 | 0.045 | 44.8% |
| Ethnicity | Reduction, decision tree | 1 / 5 | 0.603 | 0.553 | 0.578 | 0.040 | 45.2% |
| Ethnicity | Decision tree, no constraint | 1 / 5 | 0.608 | 0.549 | 0.578 | 0.040 | 45.6% |
| Ethnicity | Reduction, random forest | 0 / 5 | 0.497 | 0.690 | 0.594 | 0.048 | 31.6% |
| Ethnicity | Random forest, no constraint | 0 / 5 | 0.497 | 0.691 | 0.594 | 0.048 | 31.5% |
| Insurance | Original model | 4 / 5 | 0.672 | 0.562 | 0.617 | 0.045 | 44.5% |
| Insurance | Threshold optimizer (post-processing) | 1 / 5 | 0.608 | 0.612 | 0.610 | 0.046 | 39.4% |
| Insurance | Reduction, decision tree * | 1 / 5 | 0.605 | 0.532 | 0.569 | 0.038 | 47.2% |
| Insurance | Decision tree, no constraint | 4 / 5 | 0.649 | 0.490 | 0.569 | 0.037 | 51.4% |
| Insurance | Reduction, random forest | 1 / 5 | 0.505 | 0.666 | 0.586 | 0.044 | 33.9% |
| Insurance | Random forest, no constraint | 4 / 5 | 0.504 | 0.689 | 0.596 | 0.047 | 31.7% |
| Area income | Original model * | 0 / 5 | 0.671 | 0.573 | 0.622 | 0.047 | 43.4% |
| Area income | Threshold optimizer (post-processing) | 0 / 5 | 0.669 | 0.542 | 0.606 | 0.043 | 46.4% |
| Area income | Reduction, decision tree | 0 / 5 | 0.582 | 0.558 | 0.570 | 0.039 | 44.6% |
| Area income | Decision tree, no constraint | 0 / 5 | 0.582 | 0.560 | 0.571 | 0.039 | 44.5% |
| Area income | Reduction, random forest | 0 / 5 | 0.508 | 0.682 | 0.595 | 0.047 | 32.4% |
| Area income | Random forest, no constraint | 2 / 5 | 0.507 | 0.692 | 0.599 | 0.049 | 31.4% |
| Area education | Original model * | 0 / 5 | 0.670 | 0.573 | 0.622 | 0.046 | 43.4% |
| Area education | Threshold optimizer (post-processing) | 0 / 5 | 0.672 | 0.558 | 0.615 | 0.045 | 44.9% |
| Area education | Reduction, decision tree | 0 / 5 | 0.612 | 0.529 | 0.571 | 0.039 | 47.5% |
| Area education | Decision tree, no constraint | 0 / 5 | 0.616 | 0.535 | 0.576 | 0.040 | 46.9% |
| Area education | Reduction, random forest | 0 / 5 | 0.499 | 0.680 | 0.589 | 0.046 | 32.5% |
| Area education | Random forest, no constraint | 2 / 5 | 0.506 | 0.690 | 0.598 | 0.048 | 31.6% |
| Residence | Original model | 3 / 5 | 0.681 | 0.557 | 0.619 | 0.046 | 45.0% |
| Residence | Threshold optimizer (post-processing) * | 2 / 5 | 0.484 | 0.692 | 0.588 | 0.046 | 31.3% |
| Residence | Reduction, decision tree | 0 / 5 | 0.593 | 0.545 | 0.569 | 0.039 | 45.9% |
| Residence | Decision tree, no constraint | 0 / 5 | 0.595 | 0.545 | 0.570 | 0.039 | 45.9% |
| Residence | Reduction, random forest | 0 / 5 | 0.505 | 0.680 | 0.593 | 0.047 | 32.6% |
| Residence | Random forest, no constraint | 1 / 5 | 0.500 | 0.689 | 0.595 | 0.048 | 31.7% |

\* the strategy reported for the attribute, which is the original model where mitigation was not needed. Ratios out of range are counted over adequately powered subcohorts, test set.

## Every strategy, side by side

| Attribute | Subcohort (vs reference) | Strategy | EOR | PPR | SPR | AER | PER |
|---|---|---|---:|---:|---:|---:|---:|
| Sex | Female (vs Male) | Original model | 0.90 | 1.04 | 0.82 | 1.15 | 0.82 |
| Sex | Female (vs Male) | Threshold optimizer (post-processing) | 0.98 | 0.91 | 1.02 | 0.97 | 1.03 |
| Sex | Female (vs Male) | Reduction, decision tree | 1.02 | 1.01 | 0.97 | 1.03 | 0.97 |
| Sex | Female (vs Male) | Reduction, random forest | 0.94 | 0.96 | 0.94 | 1.03 | 0.94 |
| Sex | Female (vs Male) | Decision tree, no constraint | 0.97 | 1.04 | 0.90 | 1.08 | 0.90 |
| Sex | Female (vs Male) | Random forest, no constraint | 0.85 | 1.02 | **0.80** | 1.10 | **0.79** |
| Age | 65 or older (vs Under 65) | Original model | 1.23 | 1.18 | 1.22 | 0.87 | 1.21 |
| Age | 65 or older (vs Under 65) | Threshold optimizer (post-processing) | 1.08 | **1.27** | 0.99 | 1.02 | 0.99 |
| Age | 65 or older (vs Under 65) | Reduction, decision tree | 1.04 | 1.19 | 1.02 | 0.99 | 1.02 |
| Age | 65 or older (vs Under 65) | Reduction, random forest | 1.16 | **1.28** | 1.06 | 0.98 | 1.05 |
| Age | 65 or older (vs Under 65) | Decision tree, no constraint | 1.25 | 1.12 | **1.30** | 0.83 | **1.30** |
| Age | 65 or older (vs Under 65) | Random forest, no constraint | **1.40** | 1.18 | **1.38** | 0.87 | **1.38** |
| Race | Non-White (vs White) | Original model | 0.99 | **0.79** | 1.12 | 0.91 | 1.12 |
| Race | Non-White (vs White) | Threshold optimizer (post-processing) | 0.89 | **0.79** | 0.99 | 1.00 | 1.00 |
| Race | Non-White (vs White) | Reduction, decision tree | 0.93 | 0.83 | 0.99 | 1.00 | 0.99 |
| Race | Non-White (vs White) | Reduction, random forest | 0.91 | **0.77** | 1.04 | 0.98 | 1.05 |
| Race | Non-White (vs White) | Decision tree, no constraint | 1.06 | **0.76** | 1.23 | 0.85 | 1.24 |
| Race | Non-White (vs White) | Random forest, no constraint | 1.07 | **0.75** | **1.25** | 0.89 | **1.27** |
| Ethnicity | Hispanic (vs Non-Hispanic) | Original model | 1.06 | **1.44** | 0.89 | 1.10 | 0.88 |
| Ethnicity | Hispanic (vs Non-Hispanic) | Threshold optimizer (post-processing) | 0.87 | 1.01 | 1.03 | 0.97 | 1.04 |
| Ethnicity | Hispanic (vs Non-Hispanic) | Reduction, decision tree | 1.13 | **1.37** | 0.99 | 1.02 | 0.98 |
| Ethnicity | Hispanic (vs Non-Hispanic) | Reduction, random forest | 0.96 | 1.18 | 0.98 | 1.01 | 0.98 |
| Ethnicity | Hispanic (vs Non-Hispanic) | Decision tree, no constraint | 1.07 | **1.41** | 0.92 | 1.08 | 0.91 |
| Ethnicity | Hispanic (vs Non-Hispanic) | Random forest, no constraint | 0.97 | 1.17 | 0.99 | 1.00 | 0.99 |
| Insurance | Medicare, Medicaid or uninsured (vs Private) | Original model | **1.38** | 1.18 | **1.54** | **0.74** | **1.55** |
| Insurance | Medicare, Medicaid or uninsured (vs Private) | Threshold optimizer (post-processing) | 1.00 | **1.36** | 0.98 | 1.01 | 0.98 |
| Insurance | Medicare, Medicaid or uninsured (vs Private) | Reduction, decision tree | 1.11 | **1.42** | 1.04 | 0.98 | 1.03 |
| Insurance | Medicare, Medicaid or uninsured (vs Private) | Reduction, random forest | 1.05 | **1.33** | 1.05 | 0.98 | 1.04 |
| Insurance | Medicare, Medicaid or uninsured (vs Private) | Decision tree, no constraint | **1.46** | 1.15 | **1.68** | **0.62** | **1.68** |
| Insurance | Medicare, Medicaid or uninsured (vs Private) | Random forest, no constraint | **1.62** | 1.14 | **1.89** | **0.78** | **1.89** |
| Area income | Below median (vs Above median) | Original model | 1.09 | 1.12 | 1.15 | 0.91 | 1.15 |
| Area income | Below median (vs Above median) | Threshold optimizer (post-processing) | 0.93 | 1.12 | 0.98 | 1.02 | 0.98 |
| Area income | Below median (vs Above median) | Reduction, decision tree | 0.97 | 1.12 | 1.01 | 0.99 | 1.02 |
| Area income | Below median (vs Above median) | Reduction, random forest | 1.04 | 1.17 | 1.04 | 0.98 | 1.04 |
| Area income | Below median (vs Above median) | Decision tree, no constraint | 1.14 | 1.09 | 1.23 | 0.85 | 1.23 |
| Area income | Below median (vs Above median) | Random forest, no constraint | 1.17 | 1.06 | **1.29** | 0.89 | **1.29** |
| Area education | Below median (vs Above median) | Original model | 1.12 | 0.97 | 1.19 | 0.88 | 1.19 |
| Area education | Below median (vs Above median) | Threshold optimizer (post-processing) | 1.03 | 1.08 | 0.99 | 1.01 | 0.99 |
| Area education | Below median (vs Above median) | Reduction, decision tree | 0.98 | 0.98 | 1.03 | 0.98 | 1.03 |
| Area education | Below median (vs Above median) | Reduction, random forest | 0.97 | 1.00 | 1.00 | 1.00 | 1.00 |
| Area education | Below median (vs Above median) | Decision tree, no constraint | 1.12 | 0.93 | 1.24 | 0.83 | 1.25 |
| Area education | Below median (vs Above median) | Random forest, no constraint | 1.10 | 0.90 | **1.27** | 0.90 | **1.27** |
| Residence | Rural (vs Metropolitan or urban) | Original model | 0.97 | **1.33** | **0.79** | 1.17 | **0.78** |
| Residence | Rural (vs Metropolitan or urban) | Threshold optimizer (post-processing) | **1.31** | **1.42** | 0.99 | 1.02 | 0.98 |
| Residence | Rural (vs Metropolitan or urban) | Reduction, decision tree | 0.91 | 0.99 | 0.99 | 1.01 | 0.99 |
| Residence | Rural (vs Metropolitan or urban) | Reduction, random forest | 1.08 | 1.25 | 0.93 | 1.04 | 0.92 |
| Residence | Rural (vs Metropolitan or urban) | Decision tree, no constraint | 1.06 | 1.04 | 1.09 | 0.93 | 1.10 |
| Residence | Rural (vs Metropolitan or urban) | Random forest, no constraint | 1.12 | **1.26** | 0.96 | 1.03 | 0.95 |
