# Cohort attrition, all-histology head and neck cohort

Exclusions are sequential: each record is counted against the first criterion it fails. The two outcome rows are branches from the final cohort, not further sequential steps.

| Step | Criterion | Excluded | Remaining |
|---:|---|---:|---:|
| 0 | Records in the ten NCDB PUF head and neck site files | 0 | 663,248 |
| 1 | Malignant behaviour (ICD-O-3 behaviour code 3) | 13,295 | 649,953 |
| 2 | Definitive surgery of the primary site (surgery codes 30–80 or A300–A800) | 360,262 | 289,691 |
| 3 | Analytic class of case (10–22) | 4,595 | 285,096 |
| 4 | Diagnosed 2004–2022 | 36,371 | 248,725 |
| 5 | No distant metastasis (M1) or stage IVC | 2,994 | 245,731 |
| 6 | Surgery not palliative in intent | 1,589 | 244,142 |
| 7 | Surgery code recorded | 0 | 244,142 |
| 8 | Age recorded and sex male or female | 0 | 244,142 |
| 9 | Outcome recorded: extended length of stay (analytic set for that model) * | 25,758 | 218,384 |
| 10 | Outcome recorded: unplanned 30-day readmission (analytic set for that model) * | 4,717 | 239,425 |

\* branch from the final cohort (missing outcome), not a sequential step.
