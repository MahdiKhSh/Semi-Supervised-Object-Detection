Research archive branch. Original source README: [README.original-v2.md](README.original-v2.md). Paths in the report are relative to [paper_results/](paper_results/).

# CoRe-SSOD v2 | Research artifact snapshot

> Work in progress — automatically generated 2026-12-04T04:29:45.448156+00:00. Not a final paper or a claim of state of the art.

## Research objective

Semi-supervised object detection on BDD100K under scarce labels. The proposed method is compared with supervised learning, Mean Teacher, Soft Teacher and Consistent Teacher as implemented in this codebase; these are not claimed to be reproduced official external benchmark scores. CoRe-SSOD uses a conformal-inspired pseudo-label risk controller, visibility/degradation-aware processing, three-zone supervision and NWD-related components. Consult the pinned source for exact equations and implementation.

## Experimental protocol

| Item | Configured primary protocol |
|---|---|
| Training source commit | `4f8ce523a0d83fa685534027e009d3e28909b158` |
| Dataset | BDD100K legacy 2018 converted labels; 70,000 train / 10,000 validation expected |
| Labeled fractions | 5%, 10% |
| Seeds | 42, 123, 2026 |
| Detector | Faster R-CNN v2 / ResNet-50 FPN |
| Batch | 16 × 2 gradient accumulation (effective 32) |
| Input max side | 800 |
| Precision | BF16 |
| Warmup / main optimizer steps | 3,000 / 12,000 |
| Learning rate | 0.01; warmup-constant / warmup-cosine |
| Main EMA / pseudo threshold | 0.9985 / 0.7 |
| Main evaluation | steps 6,000 and 12,000; all 10,000 validation images |
| CoRe calibration interval | 500 optimizer steps |
| Primary schedule | 36 trainings (including 6 warmups) |
| Planned additional experiments | 12 (CaRe and ablations), not automatically scheduled by this exporter |

Protocol above is the intended v2 configuration; inspect `metadata/experiment_plan.json` and raw logs for actual invocation differences. No dataset images are exported. Access the dataset under its original terms.

## Status

- Completed final results in CSV: **19** (primary: 19/36).
- Recorded primary optimizer steps: 192,650 / 378,000.
- Raw logs can be newer than the frozen final CSV. Active runs never count as completed endpoint results.
- All AP values in derived tables are multiplied by 100; differences are percentage points. Original CSV keeps the original units.

## Final endpoint results

| Group | Method | AP | AP50 | AP75 | AP_small | AP_medium | AP_large |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 05pct_s42 | Warmup | 15.074 | 34.237 | 11.417 | 4.703 | 17.710 | 33.058 |
| 10pct_s123 | CoRe-SSOD | 19.439 | 40.349 | 15.986 | 6.558 | 22.286 | 39.284 |
| 10pct_s123 | Consistent Teacher | 19.029 | 40.046 | 15.131 | 6.126 | 21.622 | 39.114 |
| 10pct_s123 | Mean Teacher | 18.402 | 39.049 | 14.779 | 5.873 | 21.337 | 37.954 |
| 10pct_s123 | Soft Teacher | 18.109 | 38.697 | 14.489 | 5.801 | 21.126 | 37.572 |
| 10pct_s123 | Supervised | 16.986 | 37.109 | 13.330 | 5.370 | 19.276 | 35.221 |
| 10pct_s123 | Warmup | 16.222 | 36.235 | 12.417 | 5.173 | 18.575 | 34.892 |
| 10pct_s2026 | Consistent Teacher | 18.827 | 40.062 | 15.058 | 6.035 | 21.363 | 39.472 |
| 10pct_s2026 | CoRe-SSOD | 18.716 | 39.611 | 15.239 | 6.185 | 21.530 | 39.180 |
| 10pct_s2026 | Mean Teacher | 18.199 | 38.844 | 14.616 | 5.828 | 20.851 | 38.786 |
| 10pct_s2026 | Soft Teacher | 17.816 | 38.456 | 14.291 | 5.795 | 20.386 | 38.271 |
| 10pct_s2026 | Supervised | 16.488 | 36.397 | 12.688 | 5.275 | 18.740 | 36.297 |
| 10pct_s2026 | Warmup | 15.724 | 35.447 | 11.869 | 5.053 | 18.488 | 33.234 |
| 10pct_s42 | CoRe-SSOD | 18.910 | 39.539 | 15.368 | 6.299 | 21.765 | 39.984 |
| 10pct_s42 | Consistent Teacher | 18.690 | 39.396 | 15.121 | 5.977 | 21.480 | 39.083 |
| 10pct_s42 | Mean Teacher | 18.072 | 38.261 | 14.691 | 5.827 | 20.957 | 38.280 |
| 10pct_s42 | Soft Teacher | 17.811 | 38.051 | 14.294 | 5.467 | 20.720 | 37.852 |
| 10pct_s42 | Supervised | 16.733 | 36.474 | 13.271 | 5.438 | 19.160 | 36.180 |
| 10pct_s42 | Warmup | 15.537 | 34.016 | 12.142 | 5.063 | 18.276 | 34.205 |

## Paired-seed comparison (mean ± sample SD)

| Labeled % | Method | n | AP | AP50 | AP75 | AP_small | AP_medium | AP_large |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | Supervised | 3 | 16.736 ± 0.249 | 36.660 ± 0.391 | 13.096 ± 0.355 | 5.361 ± 0.082 | 19.059 ± 0.282 | 35.899 ± 0.591 |
| 10 | Mean Teacher | 3 | 18.225 ± 0.166 | 38.718 ± 0.408 | 14.695 ± 0.082 | 5.842 ± 0.026 | 21.048 ± 0.256 | 38.340 ± 0.419 |
| 10 | Soft Teacher | 3 | 17.912 ± 0.170 | 38.401 ± 0.327 | 14.358 ± 0.114 | 5.688 ± 0.191 | 20.744 ± 0.371 | 37.898 ± 0.352 |
| 10 | Consistent Teacher | 3 | 18.849 ± 0.171 | 39.835 ± 0.380 | 15.103 ± 0.039 | 6.046 ± 0.075 | 21.488 ± 0.130 | 39.223 ± 0.216 |
| 10 | CoRe-SSOD | 3 | 19.022 ± 0.374 | 39.833 ± 0.449 | 15.531 ± 0.399 | 6.348 ± 0.191 | 21.860 ± 0.387 | 39.483 ± 0.437 |

Aggregation uses only seeds for which all five primary comparison methods have valid final records. SD is sample SD (n−1); unavailable for n=1. No hypothesis-test significance is claimed with this small sample. See `tables/paired_gains.csv` for paired differences. Missing results are not imputed. Mid-training evaluations are not used to select the reported final metric.

## Figures

![Experiment progress](paper_results/figures/experiment_progress.png)

- [05pct_s42_loss](paper_results/figures/05pct_s42_loss.pdf): 05pct_s42: Training loss; raw logged values (no interpolation).
- [05pct_s42_sup](paper_results/figures/05pct_s42_sup.pdf): 05pct_s42: Supervised loss; raw logged values (no interpolation).
- [05pct_s42_unsup](paper_results/figures/05pct_s42_unsup.pdf): 05pct_s42: Unsupervised loss; raw logged values (no interpolation).
- [05pct_s42_stability](paper_results/figures/05pct_s42_stability.pdf): 05pct_s42: Stability loss; raw logged values (no interpolation).
- [05pct_s42_lr](paper_results/figures/05pct_s42_lr.pdf): 05pct_s42: Learning rate; raw logged values (no interpolation).
- [05pct_s42_acceptance_pct](paper_results/figures/05pct_s42_acceptance_pct.pdf): 05pct_s42: Accepted candidates (%); raw logged values (no interpolation).
- [05pct_s42_candidates](paper_results/figures/05pct_s42_candidates.pdf): 05pct_s42: Pseudo-label candidates; raw logged values (no interpolation).
- [05pct_s42_accepted](paper_results/figures/05pct_s42_accepted.pdf): 05pct_s42: Accepted pseudo-labels; raw logged values (no interpolation).
- [05pct_s42_zone1_count](paper_results/figures/05pct_s42_zone1_count.pdf): 05pct_s42: Zone 1 count; raw logged values (no interpolation).
- [05pct_s42_zone2_count](paper_results/figures/05pct_s42_zone2_count.pdf): 05pct_s42: Zone 2 count; raw logged values (no interpolation).
- [05pct_s42_degradation_mean](paper_results/figures/05pct_s42_degradation_mean.pdf): 05pct_s42: Mean degradation; raw logged values (no interpolation).
- [05pct_s42_suppressed_bg](paper_results/figures/05pct_s42_suppressed_bg.pdf): 05pct_s42: Suppressed background; raw logged values (no interpolation).
- [05pct_s42_core_ssod_clear_thresholds](paper_results/figures/05pct_s42_core_ssod_clear_thresholds.pdf): 05pct_s42, core_ssod, clear: thresholds. Risk-target violations are retained.
- [05pct_s42_core_ssod_clear_risk](paper_results/figures/05pct_s42_core_ssod_clear_risk.pdf): 05pct_s42, core_ssod, clear: risk. Risk-target violations are retained.
- [05pct_s42_core_ssod_clear_fdr_recall](paper_results/figures/05pct_s42_core_ssod_clear_fdr_recall.pdf): 05pct_s42, core_ssod, clear: fdr_recall. Risk-target violations are retained.
- [05pct_s42_core_ssod_clear_effective_n](paper_results/figures/05pct_s42_core_ssod_clear_effective_n.pdf): 05pct_s42, core_ssod, clear: effective_n. Risk-target violations are retained.
- [05pct_s42_core_ssod_degraded_thresholds](paper_results/figures/05pct_s42_core_ssod_degraded_thresholds.pdf): 05pct_s42, core_ssod, degraded: thresholds. Risk-target violations are retained.
- [05pct_s42_core_ssod_degraded_risk](paper_results/figures/05pct_s42_core_ssod_degraded_risk.pdf): 05pct_s42, core_ssod, degraded: risk. Risk-target violations are retained.
- [05pct_s42_core_ssod_degraded_fdr_recall](paper_results/figures/05pct_s42_core_ssod_degraded_fdr_recall.pdf): 05pct_s42, core_ssod, degraded: fdr_recall. Risk-target violations are retained.
- [05pct_s42_core_ssod_degraded_effective_n](paper_results/figures/05pct_s42_core_ssod_degraded_effective_n.pdf): 05pct_s42, core_ssod, degraded: effective_n. Risk-target violations are retained.
- [10pct_s123_final_ap](paper_results/figures/10pct_s123_final_ap.pdf): 10pct_s123: completed endpoint AP; missing runs omitted.
- [10pct_s123_all_metrics](paper_results/figures/10pct_s123_all_metrics.pdf): 10pct_s123: six final COCO metrics.
- [10pct_s123_eval_AP](paper_results/figures/10pct_s123_eval_AP.pdf): 10pct_s123: AP on full validation; recorded evaluation points only.
- [10pct_s123_eval_AP50](paper_results/figures/10pct_s123_eval_AP50.pdf): 10pct_s123: AP50 on full validation; recorded evaluation points only.
- [10pct_s123_eval_AP75](paper_results/figures/10pct_s123_eval_AP75.pdf): 10pct_s123: AP75 on full validation; recorded evaluation points only.
- [10pct_s123_eval_AP_small](paper_results/figures/10pct_s123_eval_AP_small.pdf): 10pct_s123: AP_small on full validation; recorded evaluation points only.
- [10pct_s123_eval_AP_medium](paper_results/figures/10pct_s123_eval_AP_medium.pdf): 10pct_s123: AP_medium on full validation; recorded evaluation points only.
- [10pct_s123_eval_AP_large](paper_results/figures/10pct_s123_eval_AP_large.pdf): 10pct_s123: AP_large on full validation; recorded evaluation points only.
- [10pct_s123_loss](paper_results/figures/10pct_s123_loss.pdf): 10pct_s123: Training loss; raw logged values (no interpolation).
- [10pct_s123_sup](paper_results/figures/10pct_s123_sup.pdf): 10pct_s123: Supervised loss; raw logged values (no interpolation).
- [10pct_s123_unsup](paper_results/figures/10pct_s123_unsup.pdf): 10pct_s123: Unsupervised loss; raw logged values (no interpolation).
- [10pct_s123_stability](paper_results/figures/10pct_s123_stability.pdf): 10pct_s123: Stability loss; raw logged values (no interpolation).
- [10pct_s123_lr](paper_results/figures/10pct_s123_lr.pdf): 10pct_s123: Learning rate; raw logged values (no interpolation).
- [10pct_s123_acceptance_pct](paper_results/figures/10pct_s123_acceptance_pct.pdf): 10pct_s123: Accepted candidates (%); raw logged values (no interpolation).
- [10pct_s123_candidates](paper_results/figures/10pct_s123_candidates.pdf): 10pct_s123: Pseudo-label candidates; raw logged values (no interpolation).
- [10pct_s123_accepted](paper_results/figures/10pct_s123_accepted.pdf): 10pct_s123: Accepted pseudo-labels; raw logged values (no interpolation).
- [10pct_s123_zone1_count](paper_results/figures/10pct_s123_zone1_count.pdf): 10pct_s123: Zone 1 count; raw logged values (no interpolation).
- [10pct_s123_zone2_count](paper_results/figures/10pct_s123_zone2_count.pdf): 10pct_s123: Zone 2 count; raw logged values (no interpolation).
- [10pct_s123_degradation_mean](paper_results/figures/10pct_s123_degradation_mean.pdf): 10pct_s123: Mean degradation; raw logged values (no interpolation).
- [10pct_s123_suppressed_bg](paper_results/figures/10pct_s123_suppressed_bg.pdf): 10pct_s123: Suppressed background; raw logged values (no interpolation).
- [10pct_s123_quality_sum](paper_results/figures/10pct_s123_quality_sum.pdf): 10pct_s123: Quality sum; raw logged values (no interpolation).
- [10pct_s123_core_ssod_clear_thresholds](paper_results/figures/10pct_s123_core_ssod_clear_thresholds.pdf): 10pct_s123, core_ssod, clear: thresholds. Risk-target violations are retained.
- [10pct_s123_core_ssod_clear_risk](paper_results/figures/10pct_s123_core_ssod_clear_risk.pdf): 10pct_s123, core_ssod, clear: risk. Risk-target violations are retained.
- [10pct_s123_core_ssod_clear_fdr_recall](paper_results/figures/10pct_s123_core_ssod_clear_fdr_recall.pdf): 10pct_s123, core_ssod, clear: fdr_recall. Risk-target violations are retained.
- [10pct_s123_core_ssod_clear_effective_n](paper_results/figures/10pct_s123_core_ssod_clear_effective_n.pdf): 10pct_s123, core_ssod, clear: effective_n. Risk-target violations are retained.
- [10pct_s123_core_ssod_degraded_thresholds](paper_results/figures/10pct_s123_core_ssod_degraded_thresholds.pdf): 10pct_s123, core_ssod, degraded: thresholds. Risk-target violations are retained.
- [10pct_s123_core_ssod_degraded_risk](paper_results/figures/10pct_s123_core_ssod_degraded_risk.pdf): 10pct_s123, core_ssod, degraded: risk. Risk-target violations are retained.
- [10pct_s123_core_ssod_degraded_fdr_recall](paper_results/figures/10pct_s123_core_ssod_degraded_fdr_recall.pdf): 10pct_s123, core_ssod, degraded: fdr_recall. Risk-target violations are retained.
- [10pct_s123_core_ssod_degraded_effective_n](paper_results/figures/10pct_s123_core_ssod_degraded_effective_n.pdf): 10pct_s123, core_ssod, degraded: effective_n. Risk-target violations are retained.
- [10pct_s2026_final_ap](paper_results/figures/10pct_s2026_final_ap.pdf): 10pct_s2026: completed endpoint AP; missing runs omitted.
- [10pct_s2026_all_metrics](paper_results/figures/10pct_s2026_all_metrics.pdf): 10pct_s2026: six final COCO metrics.
- [10pct_s2026_eval_AP](paper_results/figures/10pct_s2026_eval_AP.pdf): 10pct_s2026: AP on full validation; recorded evaluation points only.
- [10pct_s2026_eval_AP50](paper_results/figures/10pct_s2026_eval_AP50.pdf): 10pct_s2026: AP50 on full validation; recorded evaluation points only.
- [10pct_s2026_eval_AP75](paper_results/figures/10pct_s2026_eval_AP75.pdf): 10pct_s2026: AP75 on full validation; recorded evaluation points only.
- [10pct_s2026_eval_AP_small](paper_results/figures/10pct_s2026_eval_AP_small.pdf): 10pct_s2026: AP_small on full validation; recorded evaluation points only.
- [10pct_s2026_eval_AP_medium](paper_results/figures/10pct_s2026_eval_AP_medium.pdf): 10pct_s2026: AP_medium on full validation; recorded evaluation points only.
- [10pct_s2026_eval_AP_large](paper_results/figures/10pct_s2026_eval_AP_large.pdf): 10pct_s2026: AP_large on full validation; recorded evaluation points only.
- [10pct_s2026_loss](paper_results/figures/10pct_s2026_loss.pdf): 10pct_s2026: Training loss; raw logged values (no interpolation).
- [10pct_s2026_sup](paper_results/figures/10pct_s2026_sup.pdf): 10pct_s2026: Supervised loss; raw logged values (no interpolation).
- [10pct_s2026_unsup](paper_results/figures/10pct_s2026_unsup.pdf): 10pct_s2026: Unsupervised loss; raw logged values (no interpolation).
- [10pct_s2026_stability](paper_results/figures/10pct_s2026_stability.pdf): 10pct_s2026: Stability loss; raw logged values (no interpolation).
- [10pct_s2026_lr](paper_results/figures/10pct_s2026_lr.pdf): 10pct_s2026: Learning rate; raw logged values (no interpolation).
- [10pct_s2026_acceptance_pct](paper_results/figures/10pct_s2026_acceptance_pct.pdf): 10pct_s2026: Accepted candidates (%); raw logged values (no interpolation).
- [10pct_s2026_candidates](paper_results/figures/10pct_s2026_candidates.pdf): 10pct_s2026: Pseudo-label candidates; raw logged values (no interpolation).
- [10pct_s2026_accepted](paper_results/figures/10pct_s2026_accepted.pdf): 10pct_s2026: Accepted pseudo-labels; raw logged values (no interpolation).
- [10pct_s2026_zone1_count](paper_results/figures/10pct_s2026_zone1_count.pdf): 10pct_s2026: Zone 1 count; raw logged values (no interpolation).
- [10pct_s2026_zone2_count](paper_results/figures/10pct_s2026_zone2_count.pdf): 10pct_s2026: Zone 2 count; raw logged values (no interpolation).
- [10pct_s2026_degradation_mean](paper_results/figures/10pct_s2026_degradation_mean.pdf): 10pct_s2026: Mean degradation; raw logged values (no interpolation).
- [10pct_s2026_suppressed_bg](paper_results/figures/10pct_s2026_suppressed_bg.pdf): 10pct_s2026: Suppressed background; raw logged values (no interpolation).
- [10pct_s2026_quality_sum](paper_results/figures/10pct_s2026_quality_sum.pdf): 10pct_s2026: Quality sum; raw logged values (no interpolation).
- [10pct_s2026_core_ssod_clear_thresholds](paper_results/figures/10pct_s2026_core_ssod_clear_thresholds.pdf): 10pct_s2026, core_ssod, clear: thresholds. Risk-target violations are retained.
- [10pct_s2026_core_ssod_clear_risk](paper_results/figures/10pct_s2026_core_ssod_clear_risk.pdf): 10pct_s2026, core_ssod, clear: risk. Risk-target violations are retained.
- [10pct_s2026_core_ssod_clear_fdr_recall](paper_results/figures/10pct_s2026_core_ssod_clear_fdr_recall.pdf): 10pct_s2026, core_ssod, clear: fdr_recall. Risk-target violations are retained.
- [10pct_s2026_core_ssod_clear_effective_n](paper_results/figures/10pct_s2026_core_ssod_clear_effective_n.pdf): 10pct_s2026, core_ssod, clear: effective_n. Risk-target violations are retained.
- [10pct_s2026_core_ssod_degraded_thresholds](paper_results/figures/10pct_s2026_core_ssod_degraded_thresholds.pdf): 10pct_s2026, core_ssod, degraded: thresholds. Risk-target violations are retained.
- [10pct_s2026_core_ssod_degraded_risk](paper_results/figures/10pct_s2026_core_ssod_degraded_risk.pdf): 10pct_s2026, core_ssod, degraded: risk. Risk-target violations are retained.
- [10pct_s2026_core_ssod_degraded_fdr_recall](paper_results/figures/10pct_s2026_core_ssod_degraded_fdr_recall.pdf): 10pct_s2026, core_ssod, degraded: fdr_recall. Risk-target violations are retained.
- [10pct_s2026_core_ssod_degraded_effective_n](paper_results/figures/10pct_s2026_core_ssod_degraded_effective_n.pdf): 10pct_s2026, core_ssod, degraded: effective_n. Risk-target violations are retained.
- [10pct_s42_final_ap](paper_results/figures/10pct_s42_final_ap.pdf): 10pct_s42: completed endpoint AP; missing runs omitted.
- [10pct_s42_all_metrics](paper_results/figures/10pct_s42_all_metrics.pdf): 10pct_s42: six final COCO metrics.
- [10pct_s42_eval_AP](paper_results/figures/10pct_s42_eval_AP.pdf): 10pct_s42: AP on full validation; recorded evaluation points only.
- [10pct_s42_eval_AP50](paper_results/figures/10pct_s42_eval_AP50.pdf): 10pct_s42: AP50 on full validation; recorded evaluation points only.
- [10pct_s42_eval_AP75](paper_results/figures/10pct_s42_eval_AP75.pdf): 10pct_s42: AP75 on full validation; recorded evaluation points only.
- [10pct_s42_eval_AP_small](paper_results/figures/10pct_s42_eval_AP_small.pdf): 10pct_s42: AP_small on full validation; recorded evaluation points only.
- [10pct_s42_eval_AP_medium](paper_results/figures/10pct_s42_eval_AP_medium.pdf): 10pct_s42: AP_medium on full validation; recorded evaluation points only.
- [10pct_s42_eval_AP_large](paper_results/figures/10pct_s42_eval_AP_large.pdf): 10pct_s42: AP_large on full validation; recorded evaluation points only.
- [10pct_s42_loss](paper_results/figures/10pct_s42_loss.pdf): 10pct_s42: Training loss; raw logged values (no interpolation).
- [10pct_s42_sup](paper_results/figures/10pct_s42_sup.pdf): 10pct_s42: Supervised loss; raw logged values (no interpolation).
- [10pct_s42_unsup](paper_results/figures/10pct_s42_unsup.pdf): 10pct_s42: Unsupervised loss; raw logged values (no interpolation).
- [10pct_s42_stability](paper_results/figures/10pct_s42_stability.pdf): 10pct_s42: Stability loss; raw logged values (no interpolation).
- [10pct_s42_lr](paper_results/figures/10pct_s42_lr.pdf): 10pct_s42: Learning rate; raw logged values (no interpolation).
- [10pct_s42_acceptance_pct](paper_results/figures/10pct_s42_acceptance_pct.pdf): 10pct_s42: Accepted candidates (%); raw logged values (no interpolation).
- [10pct_s42_candidates](paper_results/figures/10pct_s42_candidates.pdf): 10pct_s42: Pseudo-label candidates; raw logged values (no interpolation).
- [10pct_s42_accepted](paper_results/figures/10pct_s42_accepted.pdf): 10pct_s42: Accepted pseudo-labels; raw logged values (no interpolation).
- [10pct_s42_zone1_count](paper_results/figures/10pct_s42_zone1_count.pdf): 10pct_s42: Zone 1 count; raw logged values (no interpolation).
- [10pct_s42_zone2_count](paper_results/figures/10pct_s42_zone2_count.pdf): 10pct_s42: Zone 2 count; raw logged values (no interpolation).
- [10pct_s42_degradation_mean](paper_results/figures/10pct_s42_degradation_mean.pdf): 10pct_s42: Mean degradation; raw logged values (no interpolation).
- [10pct_s42_suppressed_bg](paper_results/figures/10pct_s42_suppressed_bg.pdf): 10pct_s42: Suppressed background; raw logged values (no interpolation).
- [10pct_s42_quality_sum](paper_results/figures/10pct_s42_quality_sum.pdf): 10pct_s42: Quality sum; raw logged values (no interpolation).
- [10pct_s42_core_ssod_clear_thresholds](paper_results/figures/10pct_s42_core_ssod_clear_thresholds.pdf): 10pct_s42, core_ssod, clear: thresholds. Risk-target violations are retained.
- [10pct_s42_core_ssod_clear_risk](paper_results/figures/10pct_s42_core_ssod_clear_risk.pdf): 10pct_s42, core_ssod, clear: risk. Risk-target violations are retained.
- [10pct_s42_core_ssod_clear_fdr_recall](paper_results/figures/10pct_s42_core_ssod_clear_fdr_recall.pdf): 10pct_s42, core_ssod, clear: fdr_recall. Risk-target violations are retained.
- [10pct_s42_core_ssod_clear_effective_n](paper_results/figures/10pct_s42_core_ssod_clear_effective_n.pdf): 10pct_s42, core_ssod, clear: effective_n. Risk-target violations are retained.
- [10pct_s42_core_ssod_degraded_thresholds](paper_results/figures/10pct_s42_core_ssod_degraded_thresholds.pdf): 10pct_s42, core_ssod, degraded: thresholds. Risk-target violations are retained.
- [10pct_s42_core_ssod_degraded_risk](paper_results/figures/10pct_s42_core_ssod_degraded_risk.pdf): 10pct_s42, core_ssod, degraded: risk. Risk-target violations are retained.
- [10pct_s42_core_ssod_degraded_fdr_recall](paper_results/figures/10pct_s42_core_ssod_degraded_fdr_recall.pdf): 10pct_s42, core_ssod, degraded: fdr_recall. Risk-target violations are retained.
- [10pct_s42_core_ssod_degraded_effective_n](paper_results/figures/10pct_s42_core_ssod_degraded_effective_n.pdf): 10pct_s42, core_ssod, degraded: effective_n. Risk-target violations are retained.
- [10pct_paired_mean_sd](paper_results/figures/10pct_paired_mean_sd.pdf): 10% labeled: mean ± sample SD of 3 complete paired seeds (black dots); SD unavailable if n=1.
- [10pct_paired_all_metrics](paper_results/figures/10pct_paired_all_metrics.pdf): 10% labeled: paired mean and sample SD across all six metrics; n=3.
- [10pct_paired_gains](paper_results/figures/10pct_paired_gains.pdf): 10% labeled: paired final AP differences; no significance claim.
- [experiment_progress](paper_results/figures/experiment_progress.pdf): Progress from final CSV and last logged step; not a wall-clock estimate.
- [observed_runtime](paper_results/figures/observed_runtime.pdf): Trainer-reported elapsed time; not GPU kernel timing or isolated benchmark.

Each figure is provided as 300 DPI PNG, vector PDF and SVG. Source values are in CSV. Curves are actual logged observations, not invented values. No precision–recall curve, confusion matrix, per-class AP, qualitative detections or environment-specific detection AP is inferred from aggregate COCO metrics. If such artifacts exist in the original run directories, the lightweight artifact inventory records and copies eligible files.

## Reproduce and inspect

- `tables/`: original results, derived metrics, full evaluation history, training diagnostics, paired mean/SD, LaTeX and Markdown tables.
- `logs/`: snapshot of experiment logs; `metadata/`: plan, source commit, warnings, figure index, checkpoint selections, file inventory.
- `run_artifacts/`: existing lightweight outputs from completed runs (size-limited; see inventory).
- `tools/`: export, publish and selective checkpoint download scripts.
- `metadata/selected_checkpoints.json`: best observed **final** AP seed per method and labeled fraction. These are final checkpoints, not automatically best intermediate checkpoints. Selection is for distribution, not paper statistics.
- `metadata/weights_manifest.json`: upload status, release asset names, checksums and selection flags, when publisher has run. See GitHub Releases tag `core-ssod-v2-paper-weights`. Do not load checkpoints from untrusted parties.

## Limitations and reporting checklist

The present snapshot is incomplete. Do not claim statistical superiority, state-of-the-art performance, or formal conformal risk guarantees. Report failures of `bound_satisfied` for the degraded regime, the exact calibration split and whether any warmup or baseline has seen calibration labels; audit fairness of label budgets, dataset leakage and splits, identical evaluation settings, and model selection before submission. Additional ablations, 5% results, per-class/environment AP and qualitative examples require evidence. Earlier 500-image pilot experiments used different training/evaluation protocols and are not directly comparable. Training speed depends on concurrent workloads; trainer seconds and COCO evaluation seconds are distinct.

## Citation and license

Manuscript title, authors, DOI, venue and license to be supplied by the authors. No publication or acceptance is implied. Redistribution of weights and derived artifacts must comply with institutional and dataset policies. Preserve the original code license and baseline attributions.
