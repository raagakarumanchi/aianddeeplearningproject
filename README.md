<div align="center">

<img src="website/logo.png" alt="Lesion Lab logo" width="120">

# Lesion Lab

Open-source deep learning project for melanoma classification on dermoscopic images, built for STAT UN3108 (Applied Deep Learning and AI) at Columbia University.

[Live Demo](https://aianddeeplearningproject.vercel.app/) · [Results](#key-results) · [Statistical Audit](#statistical-audit--calibration) · [Getting Started](#getting-started) · [Team](#team--responsibilities) · [License](LICENSE)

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

### Statistical Audit & Calibration

To quantify uncertainty without patient leakage, [`scripts/audit_predictions.py`](scripts/audit_predictions.py) runs **1,000 patient-clustered bootstrap replicates** (`seed = 42`) across the 412 held-out patients (6,623 images, 116 melanomas, 1.75% prevalence) in the baseline comparison (`results/splits/evaluation/audit.json`):

| Model (2-epoch baseline) | ROC-AUC (95% CI) | Average Precision (95% CI) | Brier Score | ECE |
| :--- | :---: | :---: | :---: | :---: |
| Custom CNN | 0.724 `[0.675, 0.772]` | 0.036 `[0.027, 0.062]` | 0.173 | 0.371 |
| **ResNet18** | **0.858** `[0.821, 0.892]` | **0.121** `[0.080, 0.182]` | 0.239 | 0.343 |
| **Paired gain (ResNet18 − CNN)** | **+0.135** `[+0.093, +0.179]` | **+0.085** `[+0.042, +0.140]` | — | — |

- **Statistically significant transfer-learning gain:** ResNet18 improves held-out ROC-AUC by **+0.135** (`95% CI [+0.093, +0.179]`) and Average Precision by **+0.085** (`95% CI [+0.042, +0.140]`) over the custom CNN on identical patient-clustered resamples (`χ² = 2275.9`, `p < 1e-300` via paired McNemar's test).
- **Post-hoc calibration & subgroup audit ([`results/splits/evaluation/clinical_audit.md`](results/splits/evaluation/clinical_audit.md)):** Uncalibrated class-weighted BCE outputs have high ECE (`0.371` CNN, `0.343` ResNet18), but **5-fold patient-clustered Platt scaling** cuts ResNet18 ECE to **`0.0018`** and Brier score from `0.2388` to **`0.0164`** (beating the `0.0172` prevalence-only baseline). Subgroup stratification across sex, age, and anatomical site confirms consistent ResNet18 ranking (`0.851–0.922` ROC-AUC on common sites) while exposing lower performance on `<40` (`0.032` AP) and `palms/soles` (`0.667` ROC-AUC, `n=53`).
- **Methodology & reproducibility:** See [`docs/METHODS_AND_REPRODUCIBILITY.md`](docs/METHODS_AND_REPRODUCIBILITY.md) for full experimental controls, leakage guards, and reproduction commands.

<div align="center">
  <img src="results/splits/evaluation/reliability.png" alt="Reliability and score-bin distribution" width="85%"><br>
  <sub>Reliability diagram and score-bin counts on the held-out SIIM-ISIC 2020 test set (<code>results/splits/evaluation/reliability.png</code>)</sub>
</div>

### Summary of Experimental Iterations

| Iteration | Focus | Key Finding |
| :--- | :--- | :--- |
| 1. Baseline & leakage control | Frozen patient-disjoint splits + 2-epoch CNN vs. ResNet18 | Pretrained ResNet18 outperforms custom CNN (+0.135 ROC-AUC, +0.085 AP, 95% CIs exclude 0) |
| 2. Longer training & AP selection | 10-epoch runs with `val_average_precision` checkpointing | ResNet18 improves to **0.872 ROC-AUC / 0.162 AP** (50/116 melanomas at 303 FP) |
| 3. Class-weight ablation | Reduced melanoma positive weight (`55.5 → 7.45`) | Cuts false positives (`303 → 68`) at the cost of sensitivity (`50 → 12` detected) |
| 4. Architecture comparison | Added ImageNet-pretrained **EfficientNet-B0** (10 epochs) | Matches ResNet18 ROC-AUC (**0.871**) with highest sensitivity (**53/116**) and fewer FPs (259) |
| 5. External & real-world stress test | Zero-shot evaluation on **ISIC 2019** (6,191 images) + real-world photo spot check | Pretrained backbones generalize better (0.705–0.760 ROC-AUC vs. 0.591–0.657 for CNN), while highlighting domain shift |

### Bundled demo models

| Model | Checkpoint | Validation-selected cutoff | 2020 test ROC-AUC | 2020 test average precision |
| --- | --- | ---: | ---: | ---: |
| Custom CNN | Original two-epoch run | 0.406118 | 0.724 | 0.036 |
| ResNet18 | Epoch 9 of the longer training run | 0.861446 | 0.872 | 0.162 |

The local upload demo uses these two checkpoints. The website’s baseline
comparison shows the original two-epoch CNN and ResNet18 runs. The upload
demo displays an uncalibrated model score and compares it with the cutoff
selected on validation data.

See [local demo setup](website/README.md#local-demo-checkpoint) for startup
instructions.

---

## Architecture & Repository Structure

```mermaid
flowchart LR
    Data["SIIM-ISIC 2020 & ISIC 2019"] --> Pipeline["skin_project/pipeline.py (PyTorch)"]
    Pipeline --> Results["results/splits/ (Metrics, Curves, Reports)"]
    Results --> EvalSvc["services/evaluation (FastAPI /baseline)"]
    Pipeline --> Weights["Verified Checkpoints (model.pt -> model.onnx)"]
    Weights --> InfSvc["services/inference (ONNX Runtime CPU /predict + TTA + Grad-CAM)"]
    EvalSvc --> Web["website/ (FastAPI + Static UI on Vercel)"]
    InfSvc --> Web
```

*Note: On Vercel, the `web` and `evaluation` services deploy together, while `services/inference` runs locally because the default PyTorch wheel exceeds serverless function size limits.*

<details>
<summary>View repository structure</summary>

```text
.
├── data/                       # SIIM-ISIC 2020 metadata (train.csv)
├── experiments/image_baseline/ # Early standalone prototyping suite and tests
├── poster/                     # Final presentation slides / poster PDF
├── report/                     # Two-page report PDF and evidence checklist (OUTLINE.md)
├── results/splits/             # Frozen patient-disjoint splits, evaluation CSVs, audit JSON, plots, and reports
├── scripts/                    # Prediction audit, website sync checker, and demo weight packager
├── services/
│   ├── evaluation/             # FastAPI service serving aggregate baseline metrics
│   └── inference/              # FastAPI PyTorch inference service and threshold config
├── skin_project/               # Core reproducible training and evaluation pipeline
├── tests/                      # Unit tests and end-to-end smoke evaluation
├── website/                    # Lesion Lab interactive research site and assets
├── LICENSE                     # MIT License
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
python3 scripts/audit_predictions.py --bootstrap 1000 --seed 42 --candidate resnet18 \
  --reliability-plot results/splits/evaluation/reliability.png > results/splits/evaluation/audit.json
```

### 2. Run the website locally

```sh
# Multi-service dev server (web + evaluation)
vercel dev --local

# Or quick static preview
python3 -m http.server 8000 --directory website
```

Open [http://localhost:8000](http://localhost:8000) (or the Vercel dev URL) in your browser. Both demo checkpoints are bundled. See [website/README.md](website/README.md) for the local upload demo setup.

<details>
<summary>Reproduce the longer CNN and ResNet18 experiments</summary>

Download the **SIIM-ISIC 2020 training JPEGs** from the [ISIC Challenge data page](https://challenge.isic-archive.com/data/#2020) into `data/jpeg/train/<image_name>.jpg`, then run:

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=1
python -m skin_project.pipeline train --model resnet18 --epochs 10 --patience 5 \
  --checkpoint-metric val_average_precision --out results/rerun-resnet18-long
python -m skin_project.pipeline train --model cnn --epochs 10 --patience 10 \
  --checkpoint-metric val_average_precision --out results/rerun-cnn
python -m skin_project.pipeline evaluate \
  --runs results/rerun-cnn results/rerun-resnet18-long \
  --out results/rerun-evaluation
```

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
