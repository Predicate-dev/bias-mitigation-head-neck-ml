# Fairness of the extended length of stay model, before and after bias mitigation

Original model: lightgbm, AUROC 0.833, AUPRC 0.363. Test set 43,677 operations, 4,657 events; binary subcohorts, one comparison group per attribute. Ratios are the subcohort's rate over the reference group's. **Bold** marks a ratio outside 0.80–1.25; n/e, not estimable (a rate of zero in the reference group or no positive predictions); † fewer than 50 events in the test set.

## Subcohorts included

| Attribute | Subcohort | Role | Test operations | Test events | Event rate |
|---|---|---|---:|---:|---:|
| Sex | Male | reference | 27,587 | 3,035 | 11.0% |
| Sex | Female | comparison | 16,090 | 1,622 | 10.1% |
| Age | Under 65 | reference | 24,050 | 2,307 | 9.6% |
| Age | 65 or older | comparison | 19,627 | 2,350 | 12.0% |
| Race | White | reference | 35,372 | 3,532 | 10.0% |
| Race | Non-White | comparison | 4,596 | 693 | 15.1% |
| Race | Unknown | excluded | 3,709 | 432 | 11.7% |
| Ethnicity | Non-Hispanic | reference | 40,136 | 4,251 | 10.6% |
| Ethnicity | Hispanic | comparison | 1,977 | 258 | 13.1% |
| Ethnicity | Unknown | excluded | 1,564 | 148 | 9.5% |
| Insurance | Private | reference | 18,640 | 1,346 | 7.2% |
| Insurance | Medicare, Medicaid or uninsured | comparison | 23,638 | 3,165 | 13.4% |
| Insurance | Unknown | excluded | 1,399 | 146 | 10.4% |
| Area income | Above median | reference | 23,595 | 2,262 | 9.6% |
| Area income | Below median | comparison | 13,593 | 1,687 | 12.4% |
| Area income | Unknown | excluded | 6,489 | 708 | 10.9% |
| Area education | Above median | reference | 21,176 | 1,910 | 9.0% |
| Area education | Below median | comparison | 16,075 | 2,043 | 12.7% |
| Area education | Unknown | excluded | 6,426 | 704 | 11.0% |
| Residence | Metropolitan or urban | reference | 39,808 | 4,227 | 10.6% |
| Residence | Rural | comparison | 1,743 | 190 | 10.9% |
| Residence | Unknown | excluded | 2,126 | 240 | 11.3% |

## Overview of fairness metrics

| Metric | Abbreviation | Rate compared | Formula | Interpretation |
|---|---|---|---|---|
| Equal opportunity ratio | EOR | True-positive rate | TP / (TP + FN) | Patients who have the outcome are identified at the same rate in both groups. |
| Predictive parity ratio | PPR | Positive predictive value | TP / (TP + FP) | A positive prediction is equally likely to be correct in both groups. |
| Statistical parity ratio | SPR | Positive prediction rate | (TP + FP) / N | Both groups are flagged at the same overall rate, whatever the true outcome. |
| Accuracy equality ratio | AER | Accuracy | (TP + TN) / N | Predictions are correct at the same overall rate in both groups. |
| Predictive equality ratio | PER | False-positive rate | FP / (FP + TN) | Patients who do not have the outcome are wrongly flagged at the same rate in both groups. |

## Fairness of the original extended length of stay model

| Attribute | Subcohort (vs reference) | EOR | PPR | SPR | AER | PER |
|---|---|---:|---:|---:|---:|---:|
| Sex | Female (vs Male) | 0.99 (0.96–1.02) | 0.98 (0.92–1.03) | 0.93 (0.90–0.96) | 1.02 (1.01–1.03) | 0.93 (0.90–0.96) |
| Age | 65 or older (vs Under 65) | 1.07 (1.03–1.10) | 1.05 (0.99–1.12) | **1.26 (1.23–1.30)** | 0.94 (0.93–0.95) | **1.27 (1.23–1.32)** |
| Race | Non-White (vs White) | 1.16 (1.12–1.20) | 1.18 (1.10–1.26) | **1.48 (1.43–1.53)** | 0.90 (0.88–0.92) | **1.47 (1.41–1.54)** |
| Ethnicity | Hispanic (vs Non-Hispanic) | 1.10 (1.04–1.16) | 1.07 (0.95–1.20) | **1.26 (1.19–1.33)** | 0.94 (0.91–0.97) | **1.26 (1.17–1.35)** |
| Insurance | Medicare, Medicaid or uninsured (vs Private) | 1.23 (1.18–1.28) | 1.23 (1.15–1.32) | **1.85 (1.79–1.91)** | 0.86 (0.85–0.87) | **1.85 (1.78–1.91)** |
| Area income | Below median (vs Above median) | 1.06 (1.03–1.10) | 1.07 (1.00–1.13) | **1.29 (1.25–1.33)** | 0.93 (0.92–0.94) | **1.30 (1.25–1.35)** |
| Area education | Below median (vs Above median) | 1.09 (1.06–1.13) | 1.14 (1.06–1.21) | **1.36 (1.31–1.40)** | 0.92 (0.91–0.94) | **1.35 (1.30–1.40)** |
| Residence | Rural (vs Metropolitan or urban) | 1.00 (0.92–1.07) | 0.98 (0.84–1.13) | 1.04 (0.97–1.12) | 0.98 (0.96–1.01) | 1.05 (0.96–1.14) |

## Fairness of the extended length of stay model after bias mitigation

Mitigation is applied only where the original model has a ratio outside 0.80–1.25 on the calibration slice; such an attribute gets the strategy with the fewest out-of-range ratios there, kept only if it improves on the original model. 2 of 8 attributes were already fair and are reported unmitigated.

| Attribute | Subcohort (vs reference) | Strategy | EOR | PPR | SPR | AER | PER |
|---|---|---|---:|---:|---:|---:|---:|
| Sex | Female (vs Male) | None applied (original model) | 0.99 (0.96–1.02) | 0.98 (0.92–1.03) | 0.93 (0.90–0.96) | 1.02 (1.01–1.03) | 0.93 (0.90–0.96) |
| Age | 65 or older (vs Under 65) | Threshold optimizer (post-processing) | 0.99 (0.96–1.02) | **1.25 (1.19–1.33)** | 0.99 (0.96–1.01) | 1.02 (1.01–1.03) | 0.94 (0.91–0.97) |
| Race | Non-White (vs White) | Threshold optimizer (post-processing) | 0.96 (0.91–1.00) | **1.33 (1.22–1.42)** | 1.09 (1.04–1.13) | 0.99 (0.97–1.01) | 1.03 (0.98–1.08) |
| Ethnicity | Hispanic (vs Non-Hispanic) | Threshold optimizer (post-processing) | 0.92 (0.85–0.99) | 1.08 (0.96–1.22) | 1.04 (0.98–1.11) | 0.98 (0.95–1.00) | 1.04 (0.96–1.12) |
| Insurance | Medicare, Medicaid or uninsured (vs Private) | Threshold optimizer (post-processing) | 0.97 (0.94–1.01) | **1.68 (1.58–1.81)** | 1.07 (1.04–1.10) | 1.01 (1.00–1.02) | 0.98 (0.94–1.01) |
| Area income | Below median (vs Above median) | Threshold optimizer (post-processing) | 0.96 (0.93–1.00) | 1.18 (1.11–1.26) | 1.06 (1.02–1.09) | 0.99 (0.98–1.00) | 1.02 (0.98–1.07) |
| Area education | Below median (vs Above median) | Threshold optimizer (post-processing) | 0.96 (0.93–0.99) | **1.28 (1.21–1.36)** | 1.05 (1.02–1.08) | 1.00 (0.99–1.01) | 1.00 (0.96–1.04) |
| Residence | Rural (vs Metropolitan or urban) | None applied (original model) | 1.00 (0.92–1.07) | 0.98 (0.84–1.13) | 1.04 (0.97–1.12) | 0.98 (0.96–1.01) | 1.05 (0.96–1.14) |

| Attribute | Outcome | Why |
|---|---|---|
| Sex | None applied (original model) | already fair |
| Age | Threshold optimizer (post-processing) | fewest out-of-range ratios after mitigation |
| Race | Threshold optimizer (post-processing) | fewest out-of-range ratios after mitigation |
| Ethnicity | Threshold optimizer (post-processing) | fewest out-of-range ratios after mitigation |
| Insurance | Threshold optimizer (post-processing) | fewest out-of-range ratios after mitigation |
| Area income | Threshold optimizer (post-processing) | fewest out-of-range ratios after mitigation |
| Area education | Threshold optimizer (post-processing) | fewest out-of-range ratios after mitigation |
| Residence | None applied (original model) | already fair |

## What each strategy costs

| Attribute | Strategy | Ratios out of range | Sensitivity | Specificity | Balanced accuracy | PPV | Flagged |
|---|---|---:|---:|---:|---:|---:|---:|
| Sex | Original model * | 0 / 5 | 0.777 | 0.746 | 0.762 | 0.268 | 30.9% |
| Sex | Threshold optimizer (post-processing) | 0 / 5 | 0.776 | 0.741 | 0.758 | 0.263 | 31.4% |
| Sex | Reduction, decision tree | 0 / 5 | 0.786 | 0.703 | 0.745 | 0.240 | 34.9% |
| Sex | Decision tree, no constraint | 0 / 5 | 0.786 | 0.706 | 0.746 | 0.242 | 34.7% |
| Sex | Reduction, random forest | 0 / 5 | 0.780 | 0.719 | 0.750 | 0.249 | 33.4% |
| Sex | Random forest, no constraint | 0 / 5 | 0.782 | 0.715 | 0.749 | 0.247 | 33.8% |
| Age | Original model | 2 / 5 | 0.777 | 0.746 | 0.762 | 0.268 | 30.9% |
| Age | Threshold optimizer (post-processing) * | 1 / 5 | 0.776 | 0.735 | 0.756 | 0.259 | 32.0% |
| Age | Reduction, decision tree | 0 / 5 | 0.786 | 0.700 | 0.743 | 0.238 | 35.2% |
| Age | Decision tree, no constraint | 0 / 5 | 0.786 | 0.706 | 0.746 | 0.242 | 34.7% |
| Age | Reduction, random forest | 0 / 5 | 0.783 | 0.714 | 0.748 | 0.246 | 33.9% |
| Age | Random forest, no constraint | 0 / 5 | 0.782 | 0.715 | 0.749 | 0.247 | 33.8% |
| Race | Original model | 2 / 5 | 0.773 | 0.749 | 0.761 | 0.267 | 30.6% |
| Race | Threshold optimizer (post-processing) * | 1 / 5 | 0.781 | 0.731 | 0.756 | 0.256 | 32.3% |
| Race | Reduction, decision tree | 1 / 5 | 0.785 | 0.706 | 0.746 | 0.240 | 34.6% |
| Race | Decision tree, no constraint | 1 / 5 | 0.790 | 0.702 | 0.746 | 0.239 | 35.0% |
| Race | Reduction, random forest | 1 / 5 | 0.778 | 0.710 | 0.744 | 0.241 | 34.1% |
| Race | Random forest, no constraint | 3 / 5 | 0.781 | 0.718 | 0.749 | 0.246 | 33.5% |
| Ethnicity | Original model | 2 / 5 | 0.777 | 0.746 | 0.762 | 0.268 | 31.0% |
| Ethnicity | Threshold optimizer (post-processing) * | 0 / 5 | 0.770 | 0.748 | 0.759 | 0.268 | 30.8% |
| Ethnicity | Reduction, decision tree | 0 / 5 | 0.787 | 0.704 | 0.746 | 0.242 | 34.8% |
| Ethnicity | Decision tree, no constraint | 0 / 5 | 0.785 | 0.706 | 0.746 | 0.242 | 34.7% |
| Ethnicity | Reduction, random forest | 0 / 5 | 0.782 | 0.715 | 0.749 | 0.248 | 33.8% |
| Ethnicity | Random forest, no constraint | 0 / 5 | 0.784 | 0.716 | 0.750 | 0.249 | 33.8% |
| Insurance | Original model | 2 / 5 | 0.780 | 0.748 | 0.764 | 0.270 | 30.9% |
| Insurance | Threshold optimizer (post-processing) * | 1 / 5 | 0.757 | 0.734 | 0.746 | 0.254 | 31.8% |
| Insurance | Reduction, decision tree | 1 / 5 | 0.787 | 0.690 | 0.739 | 0.233 | 36.1% |
| Insurance | Decision tree, no constraint | 4 / 5 | 0.788 | 0.710 | 0.749 | 0.245 | 34.3% |
| Insurance | Reduction, random forest | 1 / 5 | 0.777 | 0.709 | 0.743 | 0.242 | 34.2% |
| Insurance | Random forest, no constraint | 3 / 5 | 0.783 | 0.721 | 0.752 | 0.251 | 33.3% |
| Area income | Original model | 2 / 5 | 0.779 | 0.748 | 0.763 | 0.269 | 30.8% |
| Area income | Threshold optimizer (post-processing) * | 0 / 5 | 0.780 | 0.741 | 0.761 | 0.264 | 31.4% |
| Area income | Reduction, decision tree | 0 / 5 | 0.772 | 0.714 | 0.743 | 0.243 | 33.7% |
| Area income | Decision tree, no constraint | 2 / 5 | 0.772 | 0.719 | 0.746 | 0.246 | 33.3% |
| Area income | Reduction, random forest | 0 / 5 | 0.778 | 0.718 | 0.748 | 0.247 | 33.5% |
| Area income | Random forest, no constraint | 2 / 5 | 0.783 | 0.723 | 0.753 | 0.252 | 33.1% |
| Area education | Original model | 2 / 5 | 0.779 | 0.748 | 0.764 | 0.269 | 30.8% |
| Area education | Threshold optimizer (post-processing) * | 1 / 5 | 0.762 | 0.752 | 0.757 | 0.267 | 30.3% |
| Area education | Reduction, decision tree | 1 / 5 | 0.764 | 0.722 | 0.743 | 0.246 | 32.9% |
| Area education | Decision tree, no constraint | 2 / 5 | 0.772 | 0.719 | 0.746 | 0.246 | 33.3% |
| Area education | Reduction, random forest | 1 / 5 | 0.778 | 0.715 | 0.747 | 0.245 | 33.8% |
| Area education | Random forest, no constraint | 2 / 5 | 0.780 | 0.724 | 0.752 | 0.251 | 33.0% |
| Residence | Original model * | 0 / 5 | 0.781 | 0.746 | 0.763 | 0.268 | 31.0% |
| Residence | Threshold optimizer (post-processing) | 0 / 5 | 0.808 | 0.711 | 0.759 | 0.250 | 34.4% |
| Residence | Reduction, decision tree | 0 / 5 | 0.793 | 0.699 | 0.746 | 0.239 | 35.3% |
| Residence | Decision tree, no constraint | 0 / 5 | 0.789 | 0.705 | 0.747 | 0.241 | 34.8% |
| Residence | Reduction, random forest | 0 / 5 | 0.793 | 0.709 | 0.751 | 0.245 | 34.4% |
| Residence | Random forest, no constraint | 0 / 5 | 0.791 | 0.710 | 0.750 | 0.245 | 34.3% |

\* the strategy reported for the attribute, which is the original model where mitigation was not needed. Ratios out of range are counted over adequately powered subcohorts, test set.

## Every strategy, side by side

| Attribute | Subcohort (vs reference) | Strategy | EOR | PPR | SPR | AER | PER |
|---|---|---|---:|---:|---:|---:|---:|
| Sex | Female (vs Male) | Original model | 0.99 | 0.98 | 0.93 | 1.02 | 0.93 |
| Sex | Female (vs Male) | Threshold optimizer (post-processing) | 0.99 | 0.93 | 0.97 | 1.00 | 0.99 |
| Sex | Female (vs Male) | Reduction, decision tree | 1.00 | 0.97 | 0.95 | 1.02 | 0.94 |
| Sex | Female (vs Male) | Reduction, random forest | 1.01 | 0.98 | 0.95 | 1.02 | 0.94 |
| Sex | Female (vs Male) | Decision tree, no constraint | 0.99 | 1.00 | 0.91 | 1.04 | 0.90 |
| Sex | Female (vs Male) | Random forest, no constraint | 1.00 | 0.98 | 0.93 | 1.02 | 0.93 |
| Age | 65 or older (vs Under 65) | Original model | 1.07 | 1.05 | **1.26** | 0.94 | **1.27** |
| Age | 65 or older (vs Under 65) | Threshold optimizer (post-processing) | 0.99 | **1.25** | 0.99 | 1.02 | 0.94 |
| Age | 65 or older (vs Under 65) | Reduction, decision tree | 1.02 | 1.17 | 1.08 | 0.98 | 1.06 |
| Age | 65 or older (vs Under 65) | Reduction, random forest | 1.00 | 1.18 | 1.07 | 0.99 | 1.04 |
| Age | 65 or older (vs Under 65) | Decision tree, no constraint | 1.06 | 1.09 | 1.22 | 0.94 | 1.22 |
| Age | 65 or older (vs Under 65) | Random forest, no constraint | 1.06 | 1.09 | 1.21 | 0.94 | 1.21 |
| Race | Non-White (vs White) | Original model | 1.16 | 1.18 | **1.48** | 0.90 | **1.47** |
| Race | Non-White (vs White) | Threshold optimizer (post-processing) | 0.96 | **1.33** | 1.09 | 0.99 | 1.03 |
| Race | Non-White (vs White) | Reduction, decision tree | 1.03 | **1.37** | 1.13 | 0.99 | 1.07 |
| Race | Non-White (vs White) | Reduction, random forest | 1.02 | **1.36** | 1.13 | 0.98 | 1.07 |
| Race | Non-White (vs White) | Decision tree, no constraint | 1.10 | **1.33** | 1.25 | 0.95 | 1.20 |
| Race | Non-White (vs White) | Random forest, no constraint | 1.11 | **1.29** | **1.31** | 0.94 | **1.27** |
| Ethnicity | Hispanic (vs Non-Hispanic) | Original model | 1.10 | 1.07 | **1.26** | 0.94 | **1.26** |
| Ethnicity | Hispanic (vs Non-Hispanic) | Threshold optimizer (post-processing) | 0.92 | 1.08 | 1.04 | 0.98 | 1.04 |
| Ethnicity | Hispanic (vs Non-Hispanic) | Reduction, decision tree | 0.99 | 1.15 | 1.06 | 0.99 | 1.03 |
| Ethnicity | Hispanic (vs Non-Hispanic) | Reduction, random forest | 0.98 | 1.21 | 1.00 | 1.01 | 0.96 |
| Ethnicity | Hispanic (vs Non-Hispanic) | Decision tree, no constraint | 1.04 | 1.15 | 1.12 | 0.97 | 1.10 |
| Ethnicity | Hispanic (vs Non-Hispanic) | Random forest, no constraint | 1.07 | 1.14 | 1.16 | 0.97 | 1.14 |
| Insurance | Medicare, Medicaid or uninsured (vs Private) | Original model | 1.23 | 1.23 | **1.85** | 0.86 | **1.85** |
| Insurance | Medicare, Medicaid or uninsured (vs Private) | Threshold optimizer (post-processing) | 0.97 | **1.68** | 1.07 | 1.01 | 0.98 |
| Insurance | Medicare, Medicaid or uninsured (vs Private) | Reduction, decision tree | 1.05 | **1.72** | 1.13 | 1.00 | 1.04 |
| Insurance | Medicare, Medicaid or uninsured (vs Private) | Reduction, random forest | 1.03 | **1.67** | 1.14 | 0.99 | 1.05 |
| Insurance | Medicare, Medicaid or uninsured (vs Private) | Decision tree, no constraint | **1.27** | **1.30** | **1.81** | 0.84 | **1.79** |
| Insurance | Medicare, Medicaid or uninsured (vs Private) | Random forest, no constraint | 1.24 | **1.29** | **1.79** | 0.85 | **1.77** |
| Area income | Below median (vs Above median) | Original model | 1.06 | 1.07 | **1.29** | 0.93 | **1.30** |
| Area income | Below median (vs Above median) | Threshold optimizer (post-processing) | 0.96 | 1.18 | 1.06 | 0.99 | 1.02 |
| Area income | Below median (vs Above median) | Reduction, decision tree | 1.00 | 1.18 | 1.09 | 0.98 | 1.07 |
| Area income | Below median (vs Above median) | Reduction, random forest | 1.01 | 1.20 | 1.09 | 0.98 | 1.06 |
| Area income | Below median (vs Above median) | Decision tree, no constraint | 1.07 | 1.10 | **1.27** | 0.93 | **1.27** |
| Area income | Below median (vs Above median) | Random forest, no constraint | 1.08 | 1.11 | **1.26** | 0.93 | **1.25** |
| Area education | Below median (vs Above median) | Original model | 1.09 | 1.14 | **1.36** | 0.92 | **1.35** |
| Area education | Below median (vs Above median) | Threshold optimizer (post-processing) | 0.96 | **1.28** | 1.05 | 1.00 | 1.00 |
| Area education | Below median (vs Above median) | Reduction, decision tree | 1.01 | **1.29** | 1.10 | 0.99 | 1.05 |
| Area education | Below median (vs Above median) | Reduction, random forest | 1.02 | **1.30** | 1.10 | 0.99 | 1.05 |
| Area education | Below median (vs Above median) | Decision tree, no constraint | 1.07 | 1.18 | **1.27** | 0.93 | **1.26** |
| Area education | Below median (vs Above median) | Random forest, no constraint | 1.09 | 1.19 | **1.29** | 0.93 | **1.27** |
| Residence | Rural (vs Metropolitan or urban) | Original model | 1.00 | 0.98 | 1.04 | 0.98 | 1.05 |
| Residence | Rural (vs Metropolitan or urban) | Threshold optimizer (post-processing) | 0.99 | 0.99 | 1.02 | 0.99 | 1.03 |
| Residence | Rural (vs Metropolitan or urban) | Reduction, decision tree | 0.95 | 0.94 | 1.03 | 0.97 | 1.05 |
| Residence | Rural (vs Metropolitan or urban) | Reduction, random forest | 1.00 | 0.98 | 1.04 | 0.98 | 1.05 |
| Residence | Rural (vs Metropolitan or urban) | Decision tree, no constraint | 1.02 | 0.92 | 1.13 | 0.94 | 1.17 |
| Residence | Rural (vs Metropolitan or urban) | Random forest, no constraint | 1.02 | 0.93 | 1.12 | 0.95 | 1.15 |
