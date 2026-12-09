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

## Local demo checkpoint

The repository bundles the Custom CNN and epoch-9 ResNet18 checkpoints.
Their matching cutoffs and held-out metrics are in
`services/inference/thresholds.json`.

Install the local demo dependencies from the repository root in your project environment.

```sh
python -m pip install -r website/requirements.txt -r services/inference/requirements.txt uvicorn
```

Then run each of these commands from the repository root in a separate terminal.

```sh
python -m uvicorn services.inference.main:app --host 127.0.0.1 --port 8001
```

```sh
INFERENCE_URL=http://127.0.0.1:8001 \
  python -m uvicorn website.main:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) to try both models.

The published website’s baseline comparison still describes the original
two-epoch runs.
