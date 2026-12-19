# Local AI Image Studio

**Generate, edit, upscale and enhance images with AI on your own computer.**

There are no cloud services, API keys, subscriptions or telemetry. Your prompts and images never leave your machine. The studio is tuned to run well on a 6 GB graphics card (tested on a GTX 1060) and gets faster on bigger GPUs.

| | What you can do |
| --- | --- |
| 🎨 **Generate** | Text to image with Stable Diffusion 1.5 or SDXL. Negative prompt, size, steps, guidance, sampler, seed, batches, live preview, progress and ETA. |
| ✏️ **Edit** | Image to image with style presets, variations, inpainting with a mask brush, outpainting (extend a picture past its edges). |
| 🔍 **Upscale** | 2×, 3×, 4×, 8×, or straight to 2K / 4K / 8K. No visible seams; adapts to the memory your GPU has. Before/after slider. |
| ✨ **Enhance** | Face restoration, AI detail recovery, noise reduction, colour correction, contrast and tone, texture, sharpening. Each step can be switched on and tuned on its own. |
| 📚 **Library** | Every image with its prompt, model and settings, and its history (original → edited → upscaled). Search, favourites, ZIP export. |
| 🧩 **Models** | A catalog with sizes, licences and a compatibility rating for your GPU. One-click install, or import your own model files. |
| 📈 **GPU monitor** | GPU model, memory, load, temperature and power, plus the task currently running. |
| 🔌 **API** | Everything the interface does is also available as a REST API for your own scripts and services. |

## Demo

[![Demo: generate, upscale, enhance and restyle images on a GTX 1060](docs/media/demo-preview.gif)](docs/media/demo.mp4)

**[Watch the full 75-second demo (MP4)](docs/media/demo.mp4)**: text to image with a live preview, a 4× upscale, an old photo restored, a photo restyled as an oil painting, the library and the model manager. It was recorded on a 6 GB GTX 1060; waits are sped up and marked.

### Screenshots

| | |
| --- | --- |
| ![Generate page with a finished image](docs/media/generate.jpg) | ![Upscale page with a before/after slider](docs/media/upscale.jpg) |
| **Generate**: prompt, size and sampling, live preview | **Upscale**: 768×512 → 3072×2048 with Real-ESRGAN, before/after slider |
| ![Library detail with prompt, settings and versions](docs/media/library.jpg) | ![Dashboard with GPU monitor and automatic settings](docs/media/dashboard.jpg) |
| **Library**: every image with its prompt, settings and versions | **Dashboard**: GPU memory, load, temperature and the settings chosen for your card |

**Enhance**: a low-resolution photo (left) after detail recovery, face restoration and sharpening (right).

![Low-resolution portrait before and after enhancement](docs/media/enhance-before-after.jpg)

**Image editor**: the same photo restyled with the *Oil painting* preset (image to image, strength 60%).

![Lighthouse photo before and after the oil painting style](docs/media/editor-before-after.jpg)

### Example prompts

All generated with Stable Diffusion 1.5 on a GTX 1060 6 GB (25 steps, DPM++ 2M Karras, about 35 seconds each), with the negative prompt `blurry, lowres, deformed, watermark, text, jpeg artifacts, oversaturated`.

| | | |
| --- | --- | --- |
| ![Lighthouse](docs/media/examples/lighthouse.jpg) | ![Portrait](docs/media/examples/portrait.jpg) | ![City](docs/media/examples/city.jpg) |
| *A lighthouse on a basalt cliff at dusk, long exposure, soft fog over the sea, cinematic light, highly detailed photograph* (768×512, seed 1234) | *Close-up portrait of an elderly fisherman with a weathered face and grey beard, warm window light, 85mm photo, sharp focus* (512×640, seed 4242) | *Rainy neon street in Tokyo at night, reflections on wet asphalt, people with umbrellas, cyberpunk atmosphere, detailed* (768×512, seed 777) |
| ![Cabin](docs/media/examples/cabin.jpg) | ![Product](docs/media/examples/product.jpg) | ![Fantasy](docs/media/examples/fantasy.jpg) |
| *Cozy wooden cabin in a snowy pine forest, warm light in the windows, northern lights in the sky, digital painting* (768×512, seed 2026) | *Studio product photo of a ceramic coffee cup on a marble table, morning sunlight, soft shadows, minimalist, 4k* (512×512, seed 31) | *Ancient floating castle above the clouds, waterfalls pouring into the sky, epic fantasy concept art, golden hour* (512×768, seed 99) |

## Contents

- [Demo](#demo)
- [Quick start](#quick-start)
- [Requirements](#requirements)
- [Installation](#installation)
- [Install models](#install-models)
- [Using the studio](#using-the-studio)
- [Use it from other apps (REST API)](#use-it-from-other-apps-rest-api)
- [Configuration](#configuration)
- [GPU compatibility and performance](#gpu-compatibility-and-performance)
- [Privacy and security](#privacy-and-security)
- [Troubleshooting](#troubleshooting)
- [Update and uninstall](#update-and-uninstall)
- [Model licences](#model-licences)
- [For developers](#for-developers)
- [Contributing](#contributing)
- [License](#license)

## Quick start

```bash
git clone https://github.com/asimonchyk/monch-ai-image-studio.git
cd monch-ai-image-studio
./scripts/install.sh      # Windows: powershell -ExecutionPolicy Bypass -File scripts\install.ps1
./scripts/start.sh        # Windows: powershell -ExecutionPolicy Bypass -File scripts\start.ps1
```

1. Open **http://127.0.0.1:7860** in your browser.
2. Go to **Models** and install **Stable Diffusion 1.5** (2.1 GB) and **Real-ESRGAN x4plus** (67 MB).
3. Go to **Generate**, type a prompt and press **Ctrl + Enter**.

## Requirements

| | Minimum | Recommended |
| --- | --- | --- |
| Operating system | Linux, Windows 10/11 or macOS | Linux or Windows with an NVIDIA GPU |
| Python | 3.12 | 3.15 |
| Node.js | 24 (only to build the interface once) | 26 |
| GPU | none (CPU works, but slowly) | NVIDIA with 6 GB VRAM or more, driver 580+ |
| System RAM | 8 GB | 16 GB (8K upscales hold the output in RAM) |
| Disk | about 6 GB for PyTorch | plus 2–10 GB for models and room for your images |

What to expect on different hardware:

| Hardware | Experience |
| --- | --- |
| NVIDIA, 4 GB | SD 1.5 works with CPU offloading (slower). Upscaling and enhancement work. |
| **NVIDIA, 6 GB** (e.g. GTX 1060, RTX 2060) | SD 1.5 runs fully on the GPU. SDXL runs with offloading, slowly. |
| NVIDIA, 8–12 GB | SD 1.5 fast; SDXL comfortable from about 10 GB. |
| NVIDIA, 16 GB or more | Everything, including FLUX.1 [schnell] from 16 GB. |
| Apple Silicon (MPS) or CPU only | Everything works, but a single image can take minutes. |

## Installation

### Linux and macOS

```bash
./scripts/install.sh
```

### Windows (PowerShell)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install.ps1
```

The installer:

1. creates a Python virtual environment in `backend/.venv`,
2. picks the right PyTorch build for your hardware: the latest PyTorch with CUDA 13.2 for GTX 16xx / RTX 20xx and newer (driver 580+), PyTorch 2.14 with CUDA 12.6 for GTX 10xx or older drivers, the CPU build when no NVIDIA GPU is found, and the default build with Apple MPS on macOS,
3. installs the backend packages,
4. builds the web interface,
5. runs a GPU compatibility check and prints the result.

**The installer downloads no AI models.** You choose and approve those yourself (see [Install models](#install-models)).

To force a particular PyTorch build, set `TORCH_INDEX`:

```bash
TORCH_INDEX=https://download.pytorch.org/whl/cpu ./scripts/install.sh
```

### Docker

The image contains the backend, the built interface and CUDA PyTorch. GPU use needs the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) on the host.

```bash
docker compose up --build                            # NVIDIA GPU
docker compose -f docker-compose.cpu.yml up --build  # CPU only
```

- Models, images and the database are stored in `./data` on the host, so they survive container rebuilds.
- The port is published on `127.0.0.1` only, so the studio is not reachable from other machines.
- The image uses the cu132 build (GTX 16xx / RTX 20xx and newer, driver 580+). For GTX 10xx cards or older drivers, build with `--build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu126`.

### Manual installation

```bash
cd backend
python3 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132   # GTX 10xx: cu126
.venv/bin/pip install -r requirements.txt
cd ../frontend && npm install && npm run build
```

### Start

```bash
./scripts/start.sh        # Windows: scripts\start.ps1
```

Open **http://127.0.0.1:7860**. The same address serves the interface and the API.

The first generation after starting loads the model, which takes 10–30 seconds. After that it stays in memory, unless you turn **Keep models loaded between jobs** off in Settings.

## Install models

Models are never downloaded automatically. There are three ways to add them.

### 1. From the catalog (recommended)

Open **Models**, pick a model and press **Install**. A dialog shows the download size, the source, the licence and whether your GPU can run it. Nothing is downloaded until you confirm.

| Model | Size | Used for | Install? |
| --- | --- | --- | --- |
| Stable Diffusion 1.5 | 2.1 GB | Generation, image to image, basic inpainting | **Yes** |
| Real-ESRGAN x4plus | 67 MB | Default photo upscaler | **Yes** |
| Real-ESRGAN General v3 | 5 MB | Fast upscaling; detail recovery in Enhance | Recommended |
| GFPGAN v1.4 | 349 MB | Face restoration | Recommended |
| YuNet face detector | 0.2 MB | Accurate face alignment for face restoration | Recommended |
| Real-ESRGAN x2plus | 67 MB | Faithful 2× upscaling | Optional |
| Stable Diffusion 1.5 Inpainting | 2.1 GB | Much cleaner inpainting and outpainting | Optional |
| Real-ESRGAN x4plus Anime 6B | 18 MB | Anime and illustrations | Optional |
| 4x-UltraSharp | 67 MB | Crisp upscaling of AI images (**non-commercial**) | Optional |
| CodeFormer | 377 MB | Face restoration with adjustable fidelity (**non-commercial**) | Optional |
| Stable Diffusion XL 1.0 Base | 7 GB | Higher-quality generation; needs 6 GB min., 10 GB recommended | Bigger GPUs |
| FLUX.1 [schnell] | 34 GB | Needs 16 GB VRAM or more | Bigger GPUs |
| Qwen-Image | 57 GB | Needs 24 GB VRAM or more | Bigger GPUs |

Models that are too big for your GPU are marked **incompatible**, and installing one asks for an extra confirmation.

From the command line:

```bash
curl -X POST http://127.0.0.1:7860/api/models/realesrgan-x4plus/download \
     -H 'Content-Type: application/json' -d '{"confirm": true}'
```

### 2. Import a file you downloaded

In **Models → Import a model file**, choose the type and upload the file. Supported files:

- **Stable Diffusion checkpoints**: `.safetensors` (preferred) or `.ckpt`. The family (SD 1.5, SD 1.5 inpainting, SDXL) is detected automatically. Install the catalog SD 1.5 (or SDXL) first: single-file checkpoints reuse its configuration so they load fully offline.
- **Upscalers**: ESRGAN, Real-ESRGAN, SwinIR, HAT, DAT, OmniSR and other architectures supported by [spandrel](https://github.com/chaiNNer-org/spandrel) (`.pth`, `.safetensors`).
- **Face restoration**: GFPGAN and CodeFormer `.pth` files.

Every file is checked before it is added. `.pth` and `.ckpt` files are loaded in a safe mode that cannot run code hidden in the file.

### 3. Inbox folder (for large files)

Copy files into `data/models/inbox/` and press **Import** next to them in **Models**. To allow other folders, add them to `import_dirs` in `config.yaml`.

A complete diffusers model folder copied into `data/models/diffusion/<name>/` is picked up automatically.

## Using the studio

### Dashboard
Shows your GPU, its live memory use, temperature and power, the current task, and the compatibility checks. Start here if something seems slow.

### Generate
1. Choose a **Model** (or keep the default).
2. Write a **Prompt** describing the image. Optionally add a **Negative prompt** with what you don't want (for example *blurry, low quality, extra fingers*).
3. Set the **Width** and **Height**. SD 1.5 works best at 512–768 px; SDXL at about 1024 px. To get bigger images, generate small and then upscale.
4. Press **Generate** or **Ctrl + Enter**. You see a live preview, progress and the time remaining.

| Setting | What it does | Good starting value |
| --- | --- | --- |
| Steps | How many refinement rounds. More is slower; beyond 30 rarely helps. | 20–30 |
| Guidance (CFG) | How strictly to follow the prompt. Too high looks harsh. | 6–8 |
| Sampler | The method used for each round. | DPM++ 2M Karras |
| Seed | The starting random number. The same seed and settings give the same image again. | Random |
| Images | How many to make in a row (each with the next seed). | 1–4 |

Use **Reuse seed of selected image** to keep a composition you like and change only the prompt or settings.

### Image editor
Pick a source image (upload one, paste it, drop it in, or choose from the library), then choose a mode:

- **Image to image**: redraws your picture following the prompt. **Strength** sets how much changes: 0.3 keeps most of the original, 0.8 changes almost everything. **Style** adds a preset: Cinematic photo, Oil painting, Watercolor, Pencil sketch, Anime, 3D render, Pixel art.
- **Variation**: a new take on the same image, reusing its original prompt.
- **Inpaint**: paint over the area to change with the **Brush**, describe what should be there, and generate. Everything outside the mask stays exactly as it was. **Mask edge softness** blends the edges. Install *SD 1.5 Inpainting* for the best results.
- **Outpaint**: choose how many pixels to add on each side. The new area is painted to continue the picture.

**Working resolution** sets the size the model works at. Larger is more detailed but slower and uses more memory.

### Upscale
1. Pick an image.
2. Choose a **factor** (2×, 3×, 4×, 8×) or a **target** (2K, 4K, 8K).
3. Choose a model: *Real-ESRGAN x4plus* for photos, *x2plus* for a faithful 2×, *Anime 6B* for illustrations, *4x-UltraSharp* for crisp AI art.
4. Optionally switch on **Enhance after upscaling** to restore faces or sharpen in the same job.

Tile size and device are chosen automatically. Leave them on automatic unless you have a reason to change them. Compare the result with the before/after slider.

Typical times on a GTX 1060 6 GB: 512 px → 4K in about 3 minutes; 512 px → 8K in about 5.5 minutes.

### Enhance
Switch on only the steps you need. They always run in this order:

| Step | What it does |
| --- | --- |
| Noise reduction | Removes grain and compression noise. |
| Detail recovery | An AI model sharpens fine detail at the same size. |
| Face enhancement | Finds faces and restores them with GFPGAN or CodeFormer. **Fidelity** (CodeFormer only): lower = prettier, higher = closer to the original face. |
| Color correction | Fixes colour casts and stretches the tonal range. |
| Contrast and tone | Auto contrast, contrast, brightness, saturation, gamma. |
| Texture enhancement | Brings out local detail ("clarity"). |
| Sharpening | Crisper edges. **Amount** and **Radius**. |

### Library
Every upload and result is kept with its prompt, model, seed and settings. Open an image to see its **Versions** (where it came from and what was made from it). Search by prompt, file name or model, mark favourites, export a selection as a ZIP, or delete images.

Generated PNGs contain the prompt and settings. To keep prompts private when you share images, switch off **Embed prompt and settings in PNG files** in Settings.

### Settings
Most people never need to change anything here: the studio picks safe values for your GPU. The settings are:

- **Processing device**: GPU or **Use CPU only**.
- **Memory**: **Precision** (FP16/FP32), **CPU offloading**, **Attention slicing**, **Tiled VAE decoding**, **Keep models loaded between jobs**.
- **Upscaling**: **Default tile size**, **Default tile overlap**, **Fall back to the CPU** when the GPU runs out of memory.
- **Thermal pause**: pause work while the GPU is hotter than a temperature you choose.
- **Default models** for generation, upscaling and faces.
- **Privacy and storage**: PNG metadata.

Settings are saved in `data/preferences.json`.

## Use it from other apps (REST API)

Everything the interface does is available as an HTTP API, so scripts, websites, automation tools (n8n, Make, cron jobs) or AI agents can use the studio as a private image engine.

Interactive API documentation, where you can try every call, is at **http://127.0.0.1:7860/docs**.

### How jobs work

Image work takes seconds to minutes, so the API is asynchronous:

1. `POST` a request → you get `{"job_id": "...", "status": "queued"}` (HTTP 202).
2. Poll `GET /api/jobs/{job_id}` until `status` is `completed`, `failed` or `cancelled`. While running, the response has `progress` (0–1), `message`, `eta_seconds` and, for generation, a `preview`.
3. When completed, `result.images` lists the new images. Download each with `GET /api/images/{id}/file`.

Jobs run one at a time in order. A queued job shows its `queue_position`.

### Example: generate an image

```bash
JOB=$(curl -s -X POST http://127.0.0.1:7860/api/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"a lighthouse on a basalt cliff at dusk","width":512,"height":512,"steps":25,"seed":42}' | jq -r .job_id)

while :; do
  STATUS=$(curl -s http://127.0.0.1:7860/api/jobs/$JOB | jq -r .status)
  case $STATUS in queued|running) sleep 2 ;; *) break ;; esac
done
echo "Job $STATUS"

IMG=$(curl -s http://127.0.0.1:7860/api/jobs/$JOB | jq -r '.result.images[0].id')
curl -s -o lighthouse.png "http://127.0.0.1:7860/api/images/$IMG/file"
```

### Example: upload a photo, upscale to 4K with face restoration (Python)

```python
import time
import requests

API = "http://127.0.0.1:7860/api"

def wait(job_id):
    while True:
        job = requests.get(f"{API}/jobs/{job_id}").json()
        if job["status"] in ("completed", "failed", "cancelled"):
            return job
        print(f"{job['progress']:.0%} {job['message']}")
        time.sleep(1)

with open("photo.jpg", "rb") as f:
    image = requests.post(f"{API}/uploads", files={"file": f}).json()

job = requests.post(f"{API}/upscale", json={
    "image_id": image["id"],
    "mode": "resolution",
    "target": "4k",
    "enhance": {"face": {"enabled": True, "strength": 0.8}},
}).json()

done = wait(job["job_id"])
if done["status"] != "completed":
    raise SystemExit(done["error"])

out = done["result"]["images"][0]
with open("photo-4k.png", "wb") as f:
    f.write(requests.get(f"{API}/images/{out['id']}/file").content)
```

### Endpoints

| Method and path | Purpose |
| --- | --- |
| `POST /api/uploads` | Upload an image (multipart field `file`) → image record with `id` |
| `POST /api/generate` | Text to image: `prompt`, `negative_prompt`, `width`, `height`, `steps`, `cfg_scale`, `sampler`, `seed`, `batch_count`, `model_id` |
| `POST /api/img2img` | `image_id` + `mode`: `img2img`, `variation`, `inpaint` (with `mask_image`, a PNG data URL, white = repaint) or `outpaint` (with `outpaint: {left, right, top, bottom}`); `strength`, `prompt` |
| `POST /api/upscale` | `image_id` + `mode: "factor"` with `factor`, or `mode: "resolution"` with `target` (`2k`, `4k`, `8k`); optional `model_id`, `tile_size`, `device`, `enhance` |
| `POST /api/enhance` | `image_id` + `operations`: `denoise`, `detail`, `face`, `color`, `contrast`, `texture`, `sharpen`, each with `enabled` and its settings |
| `GET /api/jobs/{job_id}` | Status, progress, message, ETA, preview, result or error |
| `POST /api/jobs/{job_id}/cancel` | Cancel a queued or running job |
| `GET /api/jobs` | Recent jobs (`?active=true` for running and queued only) |
| `GET /api/images/{id}` | Image details and versions |
| `GET /api/images/{id}/file` | The image file (`?download=true` for a download name) |
| `GET /api/images/{id}/thumb` | 384 px thumbnail |
| `GET /api/history` | Library: `q`, `kind`, `favorite`, `model`, `sort`, `limit`, `offset` |
| `POST /api/history/export` | ZIP of selected images |
| `GET /api/models` | Installed models, catalog with compatibility, defaults |
| `POST /api/models/{id}/download` | Install from the catalog; requires `{"confirm": true}` |
| `GET /api/system/gpu` | Live GPU status and current task |
| `GET /api/system/info` | Hardware profile and compatibility checks |
| `GET /api/health` | Health check |

Errors come back as HTTP 400/404 with a readable message, for example *"Model 'sdxl-base' is not installed."* A job that fails while running has `status: "failed"` and the reason in `error`.

> **Important: the API has no authentication.** By default the server listens only on `127.0.0.1`, so only programs on the same computer can reach it. To call it from another machine, put it behind a reverse proxy with authentication (for example nginx or Caddy with a password or token) and set `allow_remote: true`. Never expose it directly to the internet.

## Configuration

Copy `config.example.yaml` to `config.yaml` in the project folder. Every key can also be set as an environment variable with the `STUDIO_` prefix, for example `STUDIO_PORT=7870`.

| Key | Default | Meaning |
| --- | --- | --- |
| `host` | `127.0.0.1` | Address to listen on. Anything other than localhost is refused unless `allow_remote` is true. |
| `port` | `7860` | Port for the interface and API. |
| `allow_remote` | `false` | Allow listening on a network address. There is no authentication; see the API note above. |
| `data_dir` | `./data` | Images, uploads, models, database and preferences. |
| `import_dirs` | `[]` | Extra folders the model importer may read from. |
| `max_upload_mb` | `64` | Largest image upload. |
| `max_model_upload_gb` | `16` | Largest model file upload. |
| `max_input_pixels` | `40000000` | Largest accepted input image (about 40 MP). |
| `max_output_pixels` | `58982400` | Largest output (7680 × 7680). |
| `log_level` | `info` | `debug`, `info`, `warning` or `error`. |

Everything in `data/` is yours: back it up to keep your models and library.

```
data/
  images/       generated and edited images (PNG), by month
  uploads/      your uploads: the original file (read-only) and a working copy
  thumbs/       thumbnails
  models/       installed models (diffusion/, upscalers/, face/, inbox/)
  studio.db     library and job history (SQLite)
  preferences.json
```

## GPU compatibility and performance

Check your setup at any time:

```bash
backend/.venv/bin/python scripts/check_gpu.py
```

```
[ ok ] NVIDIA GPU detected
       NVIDIA GeForce GTX 1060, 6144 MB VRAM, driver 580.196.07
[ ok ] PyTorch CUDA build matches the GPU
       torch 2.14.1+cu126, sm_61 supported
[ ok ] 6 GB class GPU
       SD 1.5 runs fully on the GPU in FP16; SDXL needs CPU offload.
```

The Dashboard shows the same checks.

| GPU | PyTorch build | Notes |
| --- | --- | --- |
| GTX 10xx (Pascal) | **cu126** | PyTorch 2.14 is the last release for these cards; CUDA 13 builds dropped Pascal. |
| GTX 16xx | cu132 (cu126 with drivers older than 580) | FP16 gives black images on these cards, so FP32 is chosen automatically. |
| RTX 20xx / 30xx / 40xx | **cu132** | cu126 with drivers older than 580. |
| RTX 50xx (Blackwell) | **cu132** | |
| No NVIDIA GPU | cpu | Generation takes minutes per image. |

### Automatic memory settings

The studio picks settings from your GPU's memory. Each can be overridden in Settings.

| VRAM | Precision | CPU offload | Attention slicing | Upscale tile |
| --- | --- | --- | --- | --- |
| < 3.5 GB | FP16 | sequential | on | 128 px |
| 3.5–5 GB | FP16 | model | on | 192 px |
| **5–7.5 GB** | **FP16** | **off** | **on** | **256 px** |
| 7.5–12 GB | FP16 | off | off | 384 px |
| > 12 GB | FP16 | off | off | 512 px |

### When memory runs out

Instead of failing, the studio retries automatically:

- **Generation**: retries with attention slicing, then model CPU offload, then sequential CPU offload.
- **Upscaling**: halves the tile size down to 64 px, then falls back to the CPU (can be switched off).
- **Face restoration**: falls back to the CPU.

Retries are reported as warnings on the result. Other safeguards: only one model is in GPU memory at a time, jobs run one after another, any job can be cancelled, and an optional thermal pause protects hot GPUs.

### Measured speed (GTX 1060 6 GB)

The test card was thermally throttling (90–97 °C), so a well-cooled card is faster.

| Task | Time |
| --- | --- |
| SD 1.5, 512 × 512, 25 steps | about 34 s (+25 s the first time the model loads) |
| Upscale 512 px → 4K, Real-ESRGAN x4plus | about 3 min |
| Upscale 512 px → 8K, 4x-UltraSharp | about 5.5 min |
| Face restoration (GFPGAN), 512 px portrait | about 7 s |

## Privacy and security

The full policies are in [PRIVACY.md](PRIVACY.md) and [SECURITY.md](SECURITY.md).

- **Everything runs locally.** No external AI services; prompts and images never leave your machine.
- **No telemetry.** Hugging Face telemetry is disabled, and models are loaded from local folders only.
- **Internet is used only for model downloads you approve.** Those requests fetch model files and send nothing else.
- **Local-only by default.** The server listens on `127.0.0.1` and refuses network addresses unless you set `allow_remote: true`. There is no login, so don't expose it to a network without a protecting proxy.
- **Safe uploads.** File type and size limits, protection against malformed and oversized images, and EXIF orientation applied. Your original uploads are kept byte for byte and read-only.
- **Restricted file access.** Files are served by id only and can never be read from outside the data folder.
- **PNG metadata.** Prompts and settings are embedded in generated PNGs by default. Turn this off in Settings if your prompts are private.
- **No content filter.** The SD 1.5 safety checker is not installed. You are responsible for what you generate, under the model licences.

## Troubleshooting

| Problem | Solution |
| --- | --- |
| "PyTorch build does not support this GPU" / "no kernel image is available" | Reinstall PyTorch for your GPU: cu126 for GTX 10xx, cu132 for everything newer. Run `scripts/check_gpu.py` to confirm. |
| Completely black images | Settings → **Precision → FP32**. |
| "The GPU ran out of memory" | Generate at 512–768 px and upscale afterwards; Settings → **CPU offloading → Model offload**; close games, browsers with video, and other GPU apps. |
| Getting slower over time; Dashboard shows 85 °C or more | The GPU is overheating and throttling. Clean the fans, improve airflow, or set **Thermal pause**. |
| "No model installed" | Install Stable Diffusion 1.5 (for generation) or an upscaler in **Models**. |
| A downloaded `.safetensors` checkpoint won't load | Install the catalog SD 1.5 (or SDXL for SDXL checkpoints) first; its configuration files are reused. |
| Inpainting looks patchy | Install **SD 1.5 Inpainting**; increase **Mask edge softness**. |
| Face enhancement changed nothing | No face was found. Faces smaller than about 24 px are skipped. Install the **YuNet** detector for better detection. |
| Blank page at http://127.0.0.1:7860 | The interface wasn't built. Run `npm install && npm run build` in `frontend/`. |
| Port 7860 is already in use | `STUDIO_PORT=7870 ./scripts/start.sh` |
| Everything is very slow | Check the Dashboard: if the device is CPU, PyTorch didn't find your GPU. Reinstall with the right `TORCH_INDEX`. |

## Update and uninstall

**Update:**

```bash
git pull
./scripts/install.sh      # updates packages and rebuilds the interface
```

Your `data/` folder (models, images, library) is kept.

**Uninstall:** stop the studio and delete the project folder. To keep your images, copy `data/images/` somewhere first. The studio installs nothing outside its own folder.

## Model licences

The studio downloads no models by itself, and none are included in this repository. Each model has its own licence, shown before you install it. Check it before using results commercially.

| Model | Licence | Commercial use |
| --- | --- | --- |
| Stable Diffusion 1.5, SD 1.5 Inpainting | CreativeML Open RAIL-M | Yes, with use restrictions |
| Stable Diffusion XL 1.0 | CreativeML Open RAIL++-M | Yes, with use restrictions |
| FLUX.1 [schnell], Qwen-Image | Apache-2.0 | Yes |
| Real-ESRGAN (all variants) | BSD-3-Clause | Yes |
| GFPGAN v1.4 | Apache-2.0 (code); see the project for the weights | Check the project |
| YuNet face detector | MIT | Yes |
| **4x-UltraSharp** | CC BY-NC-SA 4.0 | **No** |
| **CodeFormer** | S-Lab License 1.0 | **No** |

This table is a summary, not legal advice. The licence text from each model's source is what applies.

## For developers

```bash
./scripts/dev.sh     # backend with auto-reload on :7860 + Vite dev server on http://127.0.0.1:5173
```

```bash
cd backend
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest                     # API tests on CPU, no downloads needed
STUDIO_TEST_SD_DIR=../data/models/diffusion/sd15 .venv/bin/python -m pytest -k real_sd15
```

The tests run a small, randomly initialised upscaler through the real tiling and saving path, check that tiled output has no seams, inject out-of-memory errors to test the fallbacks (CUDA only), and cover uploads, the download approval gate, path traversal, the library, settings and cancellation. Real SD 1.5 generation is tested when `STUDIO_TEST_SD_DIR` is set.

**Stack:** Python, FastAPI, Pydantic, SQLite, PyTorch, Hugging Face diffusers, spandrel and OpenCV in the backend; React, TypeScript, Vite and Tailwind CSS in the frontend.

```
backend/app/
  main.py             app start-up, serves the interface, localhost guard
  api.py              REST routes
  services.py         one function per flow: generate, edit, upscale, enhance, downloads
  jobs.py             job queue (GPU worker + download worker), progress, cancellation
  hardware.py         GPU monitoring, compatibility checks, automatic settings, thermal pause
  models_registry.py  model catalog, downloads, imports
  storage.py, db.py   uploads, outputs, thumbnails, library (SQLite)
  engine/
    diffusion.py      Stable Diffusion pipelines, memory modes, out-of-memory retries
    upscale.py        tiled upscaling with seamless blending
    faces.py          face detection, alignment and restoration
    enhance.py        denoise, sharpen, texture, colour, contrast
    preview.py        live previews
frontend/src/         React interface: pages/, components/, lib/
scripts/              install, start, dev, check_gpu
```

## Contributing

Bug reports, suggestions and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md). Report security problems privately, as described in [SECURITY.md](SECURITY.md). What the studio stores and sends is described in [PRIVACY.md](PRIVACY.md). Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## License

[MIT](LICENSE) © 2026 Aliaksandr Simonchyk.

Third-party libraries keep their own licences (MIT, BSD, Apache-2.0, MPL-2.0; the bundled interface font is OFL-1.1). Model licences are listed above.
