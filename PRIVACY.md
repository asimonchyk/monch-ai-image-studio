# Privacy

Local AI Image Studio (`monch-ai-image-studio`) collects no data. It has no accounts, no analytics and no telemetry, and it uses no cloud AI service.

## What stays on your computer

Everything the studio stores is kept in the `data/` folder of the project (or the folder you set as `data_dir`):

- your uploads, generated and edited images, and their thumbnails,
- the library database (SQLite) with prompts, settings and image history,
- installed models and your settings.

Nothing is sent anywhere. Deleting the project folder removes it all.

Prompts and settings are written into generated PNG files by default, so anyone you share such a file with can read them. Turn this off in **Settings** if your prompts are private.

## When the studio uses the internet

Only when you install a model from the **Models** page and confirm the download. The studio then fetches the model files from:

- `huggingface.co` (and the Hugging Face download CDN it redirects to),
- `github.com` release downloads (and `objects.githubusercontent.com`, where GitHub stores them).

These requests download files and send nothing about you or your images, apart from what any HTTP download sends (your IP address and a user agent). Hugging Face telemetry and implicit token use are switched off.

The install scripts also download Python packages from PyPI and `download.pytorch.org`, and JavaScript packages from the npm registry. The studio itself makes no other network requests.

## Network access to the studio

The server listens on `127.0.0.1` only, unless you set `allow_remote: true`. It has no login, so anyone who can reach it can see your library. See [SECURITY.md](SECURITY.md).

Questions: open an [issue](https://github.com/asimonchyk/monch-ai-image-studio/issues).
