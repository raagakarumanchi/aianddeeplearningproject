# Project website

The static website is in `website/`.

## Preview

From the repository root:

```sh
python3 -m http.server 8000 --directory website
```

Open http://localhost:8000. Check navigation, a narrow viewport, and keyboard focus. No package installation or build step is needed.

## Vercel

Import the repository, choose **Other**, and leave the root directory at the repository root. The root `vercel.json` publishes only `website/` with empty build and install commands. Research code and data should remain outside the published directory.

Check navigation, security headers, and the custom 404 on the preview deployment before using it in production.

Documentation: https://vercel.com/docs/project-configuration/vercel-json

## Before publishing

- Check the homepage and section links.
- Open a missing URL to check the error page.
- Verify the output directory contains only website assets.
- Check the preview on a narrow screen and with keyboard navigation.
