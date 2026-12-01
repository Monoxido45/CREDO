# S1 — coverage under re-partitions of calibration ∪ test

Produced by `comparisons/tmlr_review/s1_coverage_diagnostic.py` (electric and WEC, splits 0–4,
R = 500 re-partitions, M = 40 dropout-mask replicates per point; raw outputs in
`results/tmlr_review/S1/`, not tracked).

- `coverage_repartition_by_split.csv`: mean coverage over re-partitions, per split and variant,
  with the original-partition coverage reproduced by the script next to the submitted value.
- `coverage_repartition_summary.csv`: mean over splits; `se` = between-split SD / sqrt(#splits);
  `target` = ceil((n_cal+1)(1-alpha))/(n_cal+1).

Variants: `pipeline` = calibration envelopes from B = 1000 draws and test envelopes from B = 500
(as the submitted code); `matchedB` = B = 1000 for both. `npq` = threshold from
`np.quantile(s, ceil((n+1)(1-alpha))/n)` (as the submitted code); `exact` = order statistic.
