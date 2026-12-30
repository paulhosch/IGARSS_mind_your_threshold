# Threshold rules in flood and water mapping studies

A convenience sample of studies whose models need a threshold. For each one, `threshold_studies.csv` records how the model
score is turned into a map.

| threshold rule | studies |
|---|---|
| no rule stated | 66 |
| 0.5 or most probable class | 18 |
| tuned on a metric | 8 |
| other rule | 1 |
| **all** | **93** |

84 of the 93 studies state no threshold rule or use 0.5 or the most probable class.

## Selection

The sample starts from the 109 published studies in
[death_to_precision/review](https://github.com/paulhosch/death_to_precision/tree/main/review).
A study is included if its main model gives a score for two classes, so that a threshold is needed. The 16 studies in
`excluded_studies.csv` have three or more output classes, or assign classes by clustering or prototype voting.

## Columns

| column | meaning |
|---|---|
| `datasets` | benchmarks the study reports results on |
| `model_output` | what the main model gives per pixel |
| `threshold_rule` | `not_stated`, `0.5_or_most_probable`, `tuned` (the value maximises a metric on some data) or `other` |
| `threshold_value` | value as reported |
| `tuning_metric`, `tuning_data` | metric and data used for tuning, only for `tuned` |
| `tuning_data_prevalence_stated` | whether the share of flooded pixels in the tuning data is given (`yes`), can be computed (`derivable`) or is missing (`no`), only for `tuned` |
| `evidence`, `evidence_location` | what the study says about the rule, paraphrased, and where. For `not_stated`, the location is the closest passage |
| `reason`, `details` | why a study is excluded (`excluded_studies.csv`) |

## Notes

- `not_stated` means that no rule was found in the paper. Supplements were not always checked, and one paper is listed as
  `not_stated` although its public code uses 0.5.
- 10.1145/3615886.3627747 is included because "no data" is not counted as a map class.
