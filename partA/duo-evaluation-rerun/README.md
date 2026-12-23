# Local Part A Duo evaluation rerun

Ran the unchanged `original_code/evaluate/5_evaluate_duo_predictions.py` on 2026-12-10, using the existing test logits, labels, Duo configurations, and single-model and Duo temperatures from the Hugging Face dataset snapshot `7ca515fd9afa52ade28bc26900181984c13230b4`. The evaluation ran locally on CPU with Python 3.12.16, PyTorch 2.15.0, NumPy 1.26.4, pandas 2.3.3 and scikit-learn 1.5.2. Temperatures were reused, not refitted.

Each output CSV contains 72 rows (12 Duos × 3 modes × 2 uncertainty scores). `comparison_to_saved.csv` compares every metric against the previously saved Part A Duo results, matching the model pair, mode, wrapper, uncertainty type and split. All 216 rows matched; accuracy and F1 agree exactly in every row. The largest absolute differences were:

| Test set | NLL | ECE | CP AUROC | AURC | SAC@98 |
|---|---:|---:|---:|---:|---:|
| Caltech-256 | 9.99e-8 | 2.02e-7 | 8.29e-6 | 8.74e-6 | 0 |
| ImageNet | 1.24e-7 | 1.68e-7 | 1.97e-7 | 9.08e-7 | 0.000674 |
| ImageNetV2 | 9.02e-8 | 7.45e-8 | 3.60e-7 | 3.21e-6 | 0.0001 |

These are differences in reported fractions, not percentage points. Small floating-point and ranking differences are consistent with running in a different numerical environment; their exact cause was not isolated. SAC can change when a ranking crosses a coverage threshold. `example_vs_base.csv` compares the rerun of ConvNeXt-Base + ResNet-50 with the saved temperature-scaled single-model ConvNeXt-Base baseline; the single-model metrics were not rerun.

The authors' evaluator uses the Duo probability at the base model's predicted class as the softmax-response confidence for `temperature_weighted`, as already documented in the project README. This affects uncertainty metrics and differs from the paper's stated Duo confidence; the original behavior was preserved here. Agreement with the saved files verifies reproduction of those results, not independent correctness of the logits, labels, temperatures, or paper implementation.
