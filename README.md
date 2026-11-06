# Skin lesion classification: CNN vs transfer learning

Runnable continuation of `code/ISIC2020_part1.ipynb`. The original notebook is retained as exploratory work. Use this pipeline for the final comparison; its saved split supersedes the notebook's on-the-fly split.

## Protocol

- Target: SIIM–ISIC 2020 `target` (0 non-melanoma, 1 melanoma). The binary competition label is not a universal skin-cancer diagnosis.
- Framework: PyTorch. Custom CNN from scratch vs ImageNet-pretrained ResNet18, fine-tuning all layers.
- Input: 224×224 RGB, ImageNet normalization for both; flips and ±15° rotation on training only.
- Split: seeded stratified patient-group folds, approximately 70% train / 10% validation / 20% test by images. Every patient belongs to one partition. Identical saved files are used for both models; exact counts appear in the manifest. Group constraints can produce unequal class proportions.
- Primary selection metric: validation ROC-AUC. Also report average precision, accuracy, precision, malignant recall, specificity, F1 and confusion counts. Validation F1 sets each model's threshold.
- Class weight comes only from training labels. AdamW, weight decay, dropout in CNN, early stopping. Same seed and budget; architecture effects are compared under this fixed recipe, not claimed globally optimal.

## Run

Python 3.11+ recommended. From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
# Frozen results/splits is included. Only prepare if it is absent:
# python -m skin_project.pipeline prepare
python -m skin_project.pipeline train --model cnn --out results/cnn
python -m skin_project.pipeline train --model resnet18 --out results/resnet18
# Freeze all choices before running the next command.
python -m skin_project.pipeline evaluate --runs results/cnn results/resnet18 --out results/final
```

Download competition JPEGs after accepting Kaggle access terms from https://www.kaggle.com/competitions/siim-isic-melanoma-classification/data and place them at `data/jpeg/train/<image_name>.jpg`. Metadata is already in `data/train.csv`. Images and checkpoints are intentionally excluded from Git. Missing images fail loudly; they are never silently removed. Pretrained ResNet weights require internet on first use. CUDA is used when available, otherwise CPU (slow). Numerical reproducibility across devices is not guaranteed.

`prepare` needs no JPEGs. Existing split/run/final directories are protected from overwriting. Copy the split manifest with all experiment artifacts. Do not regenerate splits after inspecting test results. Avoid evaluating many candidate runs on test; choose one run per architecture on validation first.

## Experiments and outputs

Start with the two default runs. Before final evaluation, run validation-only ablations using unique directories: `--unweighted`, `--no-augment`, and learning rates `--lr 0.001` or `--lr 0.0001`. Keep image size, split and epoch budget identical. Predeclare the search budget and select candidates by validation ROC-AUC. Report that tuning budget.

Training exports best weights, validation predictions, history and configuration. Final evaluation exports a comparison table/JSON, ROC and precision–recall curves, per-image probabilities and ranked errors with metadata. Review false positives and false negatives visually in the original images; do not infer causal explanations from correlations. Confusion counts are included in the table. No experimental performance is asserted until training and evaluation are executed.

## Vercel visualization

The dependency-free static dashboard is `web/index.html`; `vercel.json` sets its output directory. Import the repository in Vercel, select framework **Other**, leave the build command empty, and deploy the `web` directory. Load `results/final/comparison.json` through the dashboard's file picker to visualize the real comparison. The JSON stays in the browser. The dashboard is a research-results viewer; GPU training and PyTorch inference run separately, not inside Vercel functions. Deployment requires your connected Vercel account and has not been performed by this implementation.

## Report and presentation

See `report/OUTLINE.md` for the evidence checklist and slide plan. Complete findings only after the real runs. This is educational research, not a clinically validated diagnostic system.

## Reliability safeguards

Training and evaluation publish their output folder only after the command succeeds. Failed runs clean up temporary artifacts and can be retried with the same destination; completed runs remain protected from overwriting. Training sampler order has a dedicated seed so model initialization does not change the image order. Checkpoints copy model tensors to CPU without moving the live optimizer's parameters. Validation predictions retain image and patient IDs for traceability.

Invalid epoch/batch/patience values, learning rates, image sizes, model names, incomplete split manifests, non-finite losses and invalid probabilities fail with explicit errors. Checkpoint hashes are computed in chunks to avoid loading a second full copy into memory.
