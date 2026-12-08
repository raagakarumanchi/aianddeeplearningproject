# Lesion Lab website

The website presents the experiment protocol, saved results, and study limitations.

## Vercel

Import the repository with its root directory set to the repository root and
select **Services** as the Framework Preset. The root `vercel.json` defines two
FastAPI services for production.

| Service | Role |
| --- | --- |
| `web` | Public website at `/`. Serves the published aggregate comparison at `/api/evaluation`. |
| `evaluation` | Internal service serving frozen aggregate metrics at `/baseline`. |

The interactive upload demo’s Torch inference service stays in
`services/inference`, but is not deployed on Vercel yet because the default
Torch wheel exceeds the serverless function size limit. `/api/predict` returns
503 until that service is hosted separately.

The `web` function reads Vercel's injected `EVALUATION_URL` at request time.
Normal page and asset requests are independent of the results service. The
internal service packages only the aggregate comparison. Training and
per-image records stay outside both service roots.

Use a current Vercel CLI to run both services from the repository root:

```sh
vercel dev --local
```

Check `/`, `/styles.css`, and `/api/evaluation`. On the shared deployment
URL, check that `/baseline` returns 404 and `/api/evaluation` serves the
aggregate JSON. For a static-only preview, use
`python3 -m http.server 8000 --directory website`.

When the published baseline changes, update
`services/evaluation/baseline.json` from
`results/splits/evaluation/comparison.json`. The check below detects drift.

```sh
python3 scripts/check_website.py
node --check website/models.js
```

## Local demo

The presentation demo uses the epoch-9 ResNet18 checkpoint with a
validation-selected cutoff of 0.861446. Package that checkpoint with
`python scripts/package_demo_weights.py --resnet18 <model.pt>`.
For other checkpoints, pass `--evaluation <evaluation-dir>` from the matching
evaluation run. The service verifies the checkpoint hash before using its cutoff
and metrics. Restart inference after repackaging weights.

The published website’s baseline comparison describes the original two-epoch
runs. The upload result shows an uncalibrated model score.

Install the service dependencies in an active virtual environment. Run the
following commands from the repository root.

```sh
python -m pip install uvicorn -r website/requirements.txt -r services/inference/requirements.txt
```

Start the services in separate terminals with the same virtual environment
active.

```sh
python -m uvicorn services.inference.main:app --port 8011
```

```sh
python -m uvicorn services.evaluation.main:app --port 8012
```

```sh
INFERENCE_URL=http://127.0.0.1:8011 EVALUATION_URL=http://127.0.0.1:8012 \
  python -m uvicorn website.main:app --port 8010
```

Open [http://127.0.0.1:8010](http://127.0.0.1:8010). Check
[`/health`](http://127.0.0.1:8011/health) on the inference service to confirm it
sees the checkpoint.
