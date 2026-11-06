# Implementation status

Implemented against `skin-cancer-detection` and prepared for upload on `codex/skin-cancer-training-pipeline`. Vercel has not been deployed.

- Shared frozen patient-level split: 23,184 / 3,319 / 6,623 images; 1,436 / 208 / 412 patients; 410 / 58 / 116 positives.
- CNN and ResNet18 training, weighted loss, validation checkpoint and threshold selection, early stopping, configurable ablations.
- Final comparison exports predictions, errors, metrics, curves, training plots and an evidence-based Markdown report.
- Static Vercel-ready comparison dashboard, setup instructions, report evidence checklist and presentation outline.
- Five unit/integration checks passed, including training on synthetic images with no test images available. A separate synthetic two-model evaluation also passed, including plot and report exports. Dashboard JavaScript syntax and Git whitespace checks passed.

Not completed: real image download, actual scientific experiments, visual review of real errors, completed findings and final presentation, browser visual QA, and live deployment. The repository provides metadata but no JPEGs. No real model accuracy is claimed.

For a reproducible local package environment, use `requirements-tested.txt`; `requirements.txt` specifies supported ranges. Tests ran with Python 3.11 on Apple Silicon using CPU. The archive includes the generated split manifests and CSVs under `results/splits` for reuse.

Run `PYTHONPATH=. python tests/smoke_evaluation.py` to exercise full comparison/report export on temporary synthetic images and random weights. This is software verification only.
