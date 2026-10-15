# Lesion Lab website

The static research website lives in `website/`. It presents the experiment protocol and the saved baseline evaluation, with the research limitations stated alongside the results. It has no image upload, inference endpoint, or patient-data collection.

## Preview

From the repository root:

```sh
python3 -m http.server 8000 --directory website
```

Open http://localhost:8000. Check the model selector, keyboard focus, anchor links, and a narrow viewport. No npm install or frontend build is needed.

## Vercel

Import this repository into Vercel, select **Other**, and leave the Root Directory at the repository root. The root `vercel.json` sets `outputDirectory` to `website` and leaves build and install commands empty. Select this feature branch for a preview, or merge it into main for production.

Only the website directory is published; the dataset metadata and Python source are outside the output. The Python training pipeline runs separately and is not deployed as an API. The Content Security Policy allows local assets only. Security headers and custom 404 handling should be checked on the deployed preview.

Documentation: https://vercel.com/docs/project-configuration/vercel-json

## Checks

```sh
python3 scripts/check_website.py
node --check website/models.js
```

The Python check validates local assets, fragment targets, document metadata, model selector hooks, and the isolated Vercel output configuration.
