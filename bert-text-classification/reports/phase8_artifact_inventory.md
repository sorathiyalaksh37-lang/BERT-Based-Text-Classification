# Phase 8 – Artifact Inventory

All paths below are relative to `bert-text-classification/` and verified present on disk.

| Category | Artifact Path | Purpose |
|---|---|---|
| Trained Checkpoint | `models/bert/best_checkpoint/model.safetensors` | Fine-tuned `bert-base-uncased` weights (`437,958,648` bytes) |
| Trained Checkpoint | `models/bert/best_checkpoint/config.json` | Model architecture config (`BertForSequenceClassification`) |
| Trained Checkpoint | `models/bert/best_checkpoint/checkpoint_metadata.json` | Best epoch (`3`) & validation F1 (`0.915423`) metadata |
| Trained Checkpoint | `models/bert/best_checkpoint/tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `vocab.txt` | Saved WordPiece tokenizer artifacts |
| Baseline Outputs | `experiments/bert/phase8_calibration/baseline/baseline_validation_predictions.csv` | `4,956` validation logits, probs, predictions, correctness |
| Baseline Outputs | `experiments/bert/phase8_calibration/baseline/baseline_validation_logits.npz` | Compressed NumPy arrays of raw `(4956, 2)` validation logits |
| Baseline Outputs | `experiments/bert/phase8_calibration/baseline/baseline_metrics.json` | Baseline classification & calibration metrics (`ECE=0.075429`) |
| Baseline Outputs | `experiments/bert/phase8_calibration/baseline/baseline_confidence_analysis.json` | Correct vs. incorrect confidence & high-conf error summary |
| Temperature Scaling | `experiments/bert/phase8_calibration/temperature_scaling/temperature_scaler.json` | Saved scalar temperature (`T=2.1930951897198234`) & L-BFGS info |
| Temperature Scaling | `experiments/bert/phase8_calibration/temperature_scaling/calibrated_validation_predictions.csv` | `4,956` temperature-scaled probabilities & predictions |
| Temperature Scaling | `experiments/bert/phase8_calibration/temperature_scaling/calibrated_validation_logits.npz` | Compressed raw & scaled logits + calibrated probs |
| Temperature Scaling | `experiments/bert/phase8_calibration/temperature_scaling/temperature_scaling_metrics.json` | Before vs. after temperature scaling metrics |
| Calibration Eval | `experiments/bert/phase8_calibration/evaluation/calibration_comparison.json` | Detailed Step 8.4 before/after comparison |
| Calibration Eval | `experiments/bert/phase8_calibration/evaluation/calibration_bins_comparison.csv` | 15-bin reliability comparison table |
| Calibration Eval | `experiments/bert/phase8_calibration/evaluation/calibration_evaluation_report.md` | Step 8.4 evaluation report |
| Threshold Opt | `experiments/bert/phase8_calibration/threshold_optimization/threshold_sweep.csv` | `81` thresholds (`0.10`–`0.90`, step `0.01`) metrics |
| Threshold Opt | `experiments/bert/phase8_calibration/threshold_optimization/selected_threshold.json` | Selected optimal threshold (`0.43`) & default comparison |
| Threshold Opt | `experiments/bert/phase8_calibration/threshold_optimization/threshold_optimization_results.json` | Sweep summary & `P>=0.90` / `R>=0.90` threshold lists |
| Threshold Opt | `experiments/bert/phase8_calibration/threshold_optimization/threshold_optimization_report.md` | Step 8.5 threshold optimization report |
| Model Comparison | `experiments/bert/phase8_calibration/model_comparison/three_configuration_comparison.json` | Config A vs. B vs. C metrics JSON |
| Model Comparison | `experiments/bert/phase8_calibration/model_comparison/three_configuration_comparison.csv` | Config A vs. B vs. C summary CSV |
| Model Comparison | `experiments/bert/phase8_calibration/model_comparison/model_comparison_report.md` | Step 8.6 three-configuration comparison report |
| Phase 8 Charts | `reports/figures/phase8/step8_2_baseline/*.png` (`3` PNGs) | Baseline confidence distribution, reliability, correctness |
| Phase 8 Charts | `reports/figures/phase8/step8_4_calibration_evaluation/*.png` (`6` PNGs) | Before/after reliability, confidence, ECE/MCE/Brier, bins |
| Phase 8 Charts | `reports/figures/phase8/step8_5_threshold_optimization/*.png` (`5` PNGs) | Threshold vs. F1, P/R, accuracy, FP/FN, PR trade-off |
| Phase 8 Charts | `reports/figures/phase8/step8_6_model_comparison/*.png` (`6` PNGs) | 3-config classification, calibration, CM, FP/FN, ROC/PR, conf |
| Source Code | `src/models/bert/predictor.py` | `load_calibration_settings`, `extract_logits_and_predictions`, `predict_bert_sentiment` |
| Source Code | `src/evaluation/calibration.py` | ECE/Brier/LogLoss, `TemperatureScaler`, threshold & comparison utils |
| Runners | `experiments/bert/baseline_confidence.py`, `temperature_scaling.py`, `calibration_evaluation.py`, `threshold_optimization.py`, `three_config_comparison.py` | Reproducible Step 8.2–8.6 experiment scripts |
| Tests | `tests/test_bert_predictor.py`, `tests/test_calibration.py` | `25` predictor tests + `9` calibration tests |
| Documentation | `reports/phase8_calibration_and_inference_report.md`, `phase8_calibration_methodology.md`, `phase8_inference_usage.md`, `phase8_artifact_inventory.md`, `PHASE8_COMPLETION_SUMMARY.md` | Phase 8 final technical, methodology, usage & closure docs |
