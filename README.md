<div align="center">

<img src="website/logo.png" alt="Lesion Lab logo" width="120">

# Lesion Lab

Open-source deep learning project for melanoma classification on dermoscopic images, built for STAT UN3108 (Applied Deep Learning and AI) at Columbia University.

[Results](#key-results) · [Prediction Audit](#prediction-audit) · [Getting Started](#getting-started) · [Team](#team--responsibilities) · [License](#license)

</div>

---

## About The Project

**Lesion Lab** is an open-source research codebase and web application comparing a custom CNN trained from scratch against ImageNet-pretrained backbones (**ResNet18** and **EfficientNet-B0**) for binary melanoma classification.

Models are trained and evaluated on **33,126 dermoscopic images** from **SIIM-ISIC 2020** (1.75% melanoma prevalence) using frozen patient-disjoint splits, and externally tested on **6,191 named-diagnosis images** from **ISIC 2019**.

Key features:
- **Patient-disjoint data splits** with saved manifests and checksums (`results/splits/manifest.json`) to prevent patient leakage
- **Reproducible PyTorch pipeline** (`skin_project/pipeline.py`) supporting custom CNN, ResNet18, and EfficientNet-B0 with configurable class weighting and validation-metric checkpointing
- **Automated evaluation and error analysis** exporting ROC/PR curves, training histories, per-image prediction CSVs, external ISIC 2019 benchmarks, and real-world photo spot checks
- **Interactive web demo and microservices** (`website/`, `services/evaluation`, `services/inference`) backed by FastAPI and Vercel multi-service routing
- **Automated test suite** covering data splits, training options, evaluation reliability, and website metric consistency

> [!IMPORTANT]
> All models were trained and evaluated strictly for a university course project. Outputs are uncalibrated and are not intended for clinical or diagnostic use.

---

## Key Results

All six checkpoints were evaluated on the same held-out **SIIM-ISIC 2020** test set (6,623 images, 116 melanomas) and externally on **ISIC 2019** (6,191 images, 1,327 melanomas) using each checkpoint's validation-selected cutoff.

| Model | 2020 ROC-AUC | 2020 Avg Precision | 2020 Detected (of 116) | 2019 ROC-AUC | 2019 Avg Precision |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Custom CNN (2 epochs) | 0.724 | 0.036 | 84 *(2,585 FP)* | 0.657 | 0.317 |
| Custom CNN (10 epochs, ep. 8) | 0.740 | 0.037 | 41 *(889 FP)* | 0.591 | 0.253 |
| ResNet18 (2 epochs) | 0.858 | 0.121 | 18 *(100 FP)* | **0.760** | **0.489** |
| **ResNet18 (10 epochs, ep. 9)** | **0.872** | **0.162** | 50 *(303 FP)* | 0.705 | 0.396 |
| ResNet18 (reduced class weight) | 0.839 | 0.103 | 12 *(68 FP)* | 0.709 | 0.365 |
| **EfficientNet-B0 (10 epochs, ep. 7)** | 0.871 | 0.138 | **53** *(259 FP)* | 0.725 | 0.409 |

<div align="center">
  <table>
    <tr>
      <td align="center" width="50%">
        <img src="website/assets/roc-pr-curves.png" alt="ROC and Precision-Recall Curves" width="100%"><br>
        <sub>ROC and Precision-Recall Curves</sub>
      </td>
      <td align="center" width="50%">
        <img src="website/assets/confusion-matrices.png" alt="Confusion Matrices" width="100%"><br>
        <sub>Held-Out Confusion Matrices</sub>
      </td>
    </tr>
  </table>
</div>

Full evaluation reports, CSVs, and training plots are saved under [`results/splits/`](results/splits/).

---

## Prediction Audit

On 6,623 held-out images from 412 patients, the two-epoch ResNet18 improved ROC-AUC by **0.135** over the two-epoch CNN (paired 95% patient-bootstrap interval **0.093 to 0.179**). The raw scores from both checkpoints had a higher Brier score than a constant reference set to the observed melanoma prevalence. Better ranking and reliable probability estimates are distinct goals.

The [audit report](results/splits/prediction-audit/report.md) explains the calibration findings, subgroup denominators, and limits of the ISIC 2019 comparison. The analysis uses the repository’s per-image prediction exports and keeps the original checkpoints and thresholds fixed.

```sh
python scripts/audit_predictions.py
```

### 3-Seed ResNet18 Ensemble, Calibration Transfer & Uncertainty Deferral

Using the same frozen patient-disjoint SIIM–ISIC 2020 splits (`results/splits/`), we trained three independent seeds (`42, 43, 44`) of the 2-epoch ResNet18 recipe on Apple M4 MPS and evaluated equal-weight and validation-weighted ensembles at a matched 80% validation-sensitivity floor ([full report](results/splits/seed-ensemble-m4/report.md)):

| Run / Ensemble | ROC-AUC | Avg Precision | Test FP (at 80% val sens.) | Missed Melanomas | Test Sensitivity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ResNet18 2-ep (seed 42) | 0.8586 | 0.1411 | 1,792 | 18 / 116 | 84.5% |
| ResNet18 2-ep (seed 43) | 0.8582 | 0.1195 | 1,902 | 18 / 116 | 84.5% |
| ResNet18 2-ep (seed 44) | 0.8647 | 0.1293 | 1,685 | 23 / 116 | 80.2% |
| **Equal-weight 3-seed ensemble** | 0.8738 | 0.1416 | 1,577 | 20 / 116 | 82.8% |
| **Weighted 3-seed ensemble** *(0.25 / 0.375 / 0.375)* | **0.8739** | **0.1420** | **1,560** | **19 / 116** | **83.6%** |

- **Ensemble gain & false-positive reduction:** Both ensembles beat every individual seed on ROC-AUC (`0.8738–0.8739` vs. `0.8605 ± 0.0037`) and cut held-out false positives by **125–342 cases** at the 80% validation-sensitivity floor.
- **Validation-only calibration transfer ([report](results/splits/seed-ensemble-m4/calibration-weighted/report.md)):** Fitting a 1-parameter logit prior shift or 2-parameter Platt scaler strictly on `val.csv` reduced held-out ECE from **0.3136 → 0.0013**, Brier score from **0.1933 → 0.0161** (**+6.4% Brier Skill Score** over constant prevalence), and log-loss from **0.5345 → 0.0696** while preserving ROC-AUC (`0.8739`) and Average Precision (`0.1420`).
- **Epistemic uncertainty & selective deferral:** Seed disagreement correlated with predictive entropy (Spearman ρ = `0.742`), yet deferring the top 20% most uncertain lesions by seed disagreement reduced retained false positives from **1,560 → 1,352 (−208 FP)** and raised retained ROC-AUC to **0.8841**.

```sh
python scripts/calibrate_predictions.py --splits results/splits \
  --runs <seed-42> <seed-43> <seed-44> --evaluation <eval-dir> \
  --target-run weighted-seed-ensemble --out <cal-dir>
```

---

## Architecture & Repository Structure

```mermaid
flowchart LR
    Data["SIIM-ISIC 2020 & ISIC 2019"] --> Pipeline["skin_project/pipeline.py (PyTorch)"]
    Pipeline --> Results["results/splits/ (Metrics, Curves, Reports)"]
    Results --> EvalSvc["services/evaluation (FastAPI /baseline)"]
    Pipeline --> Weights["Local Checkpoint (model.pt)"]
    Weights --> InfSvc["services/inference (FastAPI /predict, local)"]
    EvalSvc --> Web["website/ (FastAPI + Static UI on Vercel)"]
    InfSvc -.-> Web
```

*Note: On Vercel, the `web` and `evaluation` services deploy together, while `services/inference` runs locally because the default PyTorch wheel exceeds serverless function size limits.*

<details>
<summary>View repository structure</summary>

```text
.
├── data/                       # SIIM-ISIC 2020 metadata (train.csv)
├── experiments/image_baseline/ # Early standalone prototyping suite and tests
├── report/                     # Presentation and evidence checklist (OUTLINE.md)
├── results/splits/             # Frozen patient-disjoint splits, evaluation CSVs, plots, and reports
├── scripts/                    # Website sync checker and demo weight packager
├── services/
│   ├── evaluation/             # FastAPI service serving aggregate baseline metrics
│   └── inference/              # FastAPI PyTorch inference service and threshold config
├── skin_project/               # Core reproducible training and evaluation pipeline
├── tests/                      # Unit tests and end-to-end smoke evaluation
├── website/                    # Lesion Lab interactive research site and assets
├── requirements.txt            # Python dependencies
└── vercel.json                 # Multi-service Vercel deployment configuration
```

</details>

---

## Getting Started

### 1. Install requirements

Requires **Python 3.9+** (supports Apple MPS, CUDA, and CPU).

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the test suite to verify your environment:

```sh
python -m unittest discover -s tests -v
PYTHONPATH=. python tests/smoke_evaluation.py
python3 scripts/check_website.py
```

### 2. Run the website locally

```sh
# Multi-service dev server (web + evaluation)
vercel dev --local

# Or quick static preview
python3 -m http.server 8000 --directory website
```

Open [http://localhost:8000](http://localhost:8000) (or the Vercel dev URL) in your browser. The [website setup guide](website/README.md#local-demo) includes the commands to connect local inference and evaluation services.

<details>
<summary>Rerun model training and evaluation</summary>

Download the **SIIM-ISIC 2020 training JPEGs** from the [ISIC Challenge data page](https://challenge.isic-archive.com/data/#2020) into `data/jpeg/train/<image_name>.jpg`, then run:

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=1
python -m skin_project.pipeline train --model resnet18 --epochs 10 --patience 5 \
  --checkpoint-metric val_average_precision --out results/rerun-resnet18-long
python -m skin_project.pipeline train --model cnn --epochs 10 --patience 5 \
  --checkpoint-metric val_average_precision --out results/rerun-cnn
python -m skin_project.pipeline evaluate \
  --runs results/rerun-cnn results/rerun-resnet18-long --out results/rerun-evaluation
```

Evaluation accepts a single run directory or multiple directories, including runs of the same architecture. Each directory must have a distinct basename. Use a fresh output directory for each evaluation.

To repeat a recipe with three training seeds on the same frozen split, run:

```sh
python -m skin_project.pipeline train --model resnet18 --epochs 2 \
  --seeds 42 43 44 --out results/resnet18-short
python -m skin_project.pipeline evaluate \
  --runs results/resnet18-short/resnet18-short-seed-{42,43,44} \
  --summarize-seeds --ensemble --out results/resnet18-short-evaluation
python scripts/audit_predictions.py --evaluation results/resnet18-short-evaluation \
  --candidate seed-ensemble > results/resnet18-short-evaluation/ensemble-audit.json
```

For the longer recipe, use `--epochs 10 --patience 5 --checkpoint-metric val_average_precision` with a new output directory. Each seed gets its own validation-selected checkpoint and cutoff. The split manifest stays fixed. The optional `--ensemble` averages the three runs’ sigmoid scores, selects an ensemble cutoff by validation F1, and adds the ensemble to the held-out comparison alongside its members. This option also needs the validation images. The audit reports paired patient-bootstrap intervals for the ensemble minus each individual run. Add `--ensemble-min-sensitivity 0.8` to the evaluation to compare its F1 cutoff with the highest cutoff that detects at least 80% of validation melanomas. Choose the floor before viewing test results. The report and `ensemble_cutoffs.json` show false positives and missed melanomas for both ensemble cutoffs and compare all three members at the same validation sensitivity floor. Held-out sensitivity can differ across runs. The 80% floor is an example for this experiment. A high floor can require a lower cutoff and more false positives. Add `--optimize-ensemble` to evaluate a weighted average alongside equal weights. The weight search minimizes validation false positives on a fixed grid, and the held-out report shows whether the reduction generalizes. Evaluation writes `per_seed.csv` and `seed_summary.csv` with ROC-AUC, average precision, recall, and specificity. A single run defaults to seed 42 and accepts `--seed` for an explicit override. If a later seed fails, rerun that seed with `--seed` and its missing output directory to preserve completed runs.


Pass `--images <cache-dir> --image-extension png` if using pre-resized 224x224 PNG caches.

</details>

---

## Team & Responsibilities

### Phase 1: Project Setup, Prototyping & Data Exploration

**Raaga (`raagakarumanchi`)**
- Initialized repository structure, project guidelines, and `README.md`
- Built the standalone image-training prototype (`experiments/image_baseline/`) with metadata checks, preprocessing, CNN/ResNet18 options, training loop, and CLI
- Wrote unit and synthetic smoke tests (`experiments/image_baseline/test_*.py`)
- Built the initial project webpage (`website/index.html`, `foundation.css`, `404.html`, `favicon.svg`) with section navigation, mobile layout, and keyboard accessibility

**Chen (`cy2779-ui`)**
- Sourced and uploaded the SIIM-ISIC 2020 metadata (`data/train.csv`)
- Built initial exploratory Jupyter notebooks (`ISIC2020_part1.ipynb`, `ISIC2020_Skin_Cancer_VSCode_v2c.ipynb`) and dataset notes (`SkinREADME.md`) to prototype data loading and modeling

### Phase 2: Reproducible ML Pipeline & Baseline Evaluations

**Raaga (`raagakarumanchi`)**
- Engineered the unified, reproducible training and evaluation pipeline (`skin_project/pipeline.py`)
- Generated frozen, patient-disjoint train/validation/test splits (`results/splits/{train,val,test}.csv`, `manifest.json`)
- Hardened checkpoint handling, validation checks, and experiment outputs
- Wrote the core test suite (`tests/test_pipeline.py`, `tests/test_reliability.py`, `tests/test_training_options.py`, `tests/smoke_evaluation.py`)
- Configured initial Vercel hosting and consolidated partner notes into `README.md`

**Chen (`cy2779-ui`)**
- Ran the 2-epoch Custom CNN vs. ResNet18 baseline training and held-out test evaluation, generating comparison tables, ROC/PR curves, training plots, and per-image prediction/error exports (`results/splits/evaluation/`)
- Extended `skin_project/pipeline.py` to support checkpoint selection by validation average precision (`val_average_precision`) and improved training progress logging
- Trained the 10-epoch ResNet18 model (`results/splits/resnet18-long/`) and documented the validation results

### Phase 3: Class-Weight Ablations, Lesion Lab Website & Services

**Raaga (`raagakarumanchi`)**
- Designed and built the **Lesion Lab** interactive research website (`website/index.html`, `styles.css`, `models.js`, `main.py`), featuring interactive metric lenses, clinical reference gallery, evaluation plots, and an upload demo flow
- Architected and implemented the FastAPI backend microservices (`services/evaluation/main.py`, `services/inference/main.py`) and multi-service Vercel configuration (`vercel.json`)
- Built helper tooling (`scripts/check_website.py`, `scripts/package_demo_weights.py`) to keep published web metrics synced with evaluation exports

**Chen (`cy2779-ui`)**
- Added configurable melanoma positive class weighting to `skin_project/pipeline.py`
- Retrained ResNet18 with reduced melanoma class weight (55.5 to 7.45), evaluated the precision/recall trade-off (`results/splits/reweighting-evaluation/`), and documented findings in `README.md`
- Conducted and documented a real-world photo spot check (`results/splits/real-world-spot-check/report.md`)

### Phase 4: Architecture Comparisons, External Validation & Demo Polish

**Raaga (`raagakarumanchi`)**
- Finalized the Lesion Lab hybrid visual design, typography, responsive layout, and Vercel production deployment
- Reviewed and merged final evaluation pull requests into `main`

**Chen (`cy2779-ui`)**
- Integrated **EfficientNet-B0** into `skin_project/pipeline.py`, trained for 10 epochs, and ran held-out evaluation (`results/splits/efficientnet-b0/`)
- Retrained the **Custom CNN** for 10 epochs and ran a 6-checkpoint held-out comparison (`results/splits/cnn-10epochs/`)
- Ran cross-dataset external evaluation of all six checkpoints on **ISIC 2019** (`results/splits/isic-2019-external-evaluation/`), including per-diagnosis breakdowns and the final conclusion in `README.md`
- Fixed Python 3.9 startup compatibility in `website/main.py` and aligned `services/inference/thresholds.json` and `website/README.md` with the epoch-9 ResNet18 demo checkpoint

---

## Limitations & Future Work

- **Single split and seed:** Reported metrics reflect one patient-disjoint split and one random seed; multi-seed and cross-validation runs would better quantify variance.
- **Prevalence shift and uncalibrated scores:** Weighted binary cross-entropy outputs are not calibrated clinical probabilities, and melanoma prevalence differs substantially between SIIM-ISIC 2020 (1.75%) and the scored ISIC 2019 subset (21.4%).
- **Planned dataset extensions:** Incorporating **HAM10000** for additional training diversity and **PAD-UFES-20** as a smartphone external test set (with strict image and patient overlap checks).
- **Hosted inference:** Deploying `services/inference` on a container host (such as Cloud Run, Render, or Fly.io) to enable live predictions on the public web deployment.

---

## Contributing

Contributions are welcome. To contribute:

1. Fork the repository and create a feature branch (`git checkout -b feature/your-change`).
2. Run the automated checks before opening a pull request:
   ```sh
   python -m unittest discover -s tests -v
   PYTHONPATH=. python tests/smoke_evaluation.py
   python3 scripts/check_website.py
   node --check website/models.js
   ```
3. Open a pull request describing your changes and any evaluation artifacts generated.

---

## References & Dataset Attribution

- International Skin Imaging Collaboration. *SIIM-ISIC 2020 Challenge Dataset* (2020). [DOI: 10.34970/2020-ds01](https://doi.org/10.34970/2020-ds01) (CC BY-NC 4.0)
- Rotemberg et al. *A patient-centric dataset of images and metadata for identifying melanomas using clinical context.* Scientific Data 8, 34 (2021). [DOI: 10.1038/s41597-021-00815-z](https://doi.org/10.1038/s41597-021-00815-z)
- ISIC 2019 Challenge Dataset. [Challenge overview](https://challenge.isic-archive.com/landing/2019/) · [Data & attribution](https://challenge.isic-archive.com/data/#2019)

---

## License

This project's source code, scripts, web application, and documentation are open source and released under the **MIT License**. Third-party datasets (SIIM-ISIC 2020 and ISIC 2019) and public-domain NCI reference images remain subject to their respective original licenses and attribution terms.

<details>
<summary>View full MIT License text</summary>

```text
MIT License

Copyright (c) 2026 Raaga Karumanchi and Chen

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

</details>
