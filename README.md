<div align="center">

# BODY Studio

### Train, use, and export your own image & video upscalers — no code.

Pick a model, point at a folder of photos, press **Train**.
When it finishes, you get a model you can use anywhere — and you can
upscale single images or whole videos right inside the app.

[![Download](https://img.shields.io/badge/Download-Latest%20Release-7c9cff?style=for-the-badge)](https://github.com/Phhofm/heart-nerve_trainner/releases/latest)

[![CI](https://github.com/Phhofm/heart-nerve_trainner/actions/workflows/ci.yml/badge.svg)](https://github.com/Phhofm/heart-nerve_trainner/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Phhofm/heart-nerve_trainner)](https://github.com/Phhofm/heart-nerve_trainner/releases)
[![License: MIT](https://img.shields.io/github/license/Phhofm/heart-nerve_trainner)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux-7c9cff)](#download)

<img src="docs/assets/app.png" width="880" alt="BODY Studio main window">

</div>

---

## What is this?

A friendly desktop app for **super-resolution** — train, run, and export the
BODY family of upscaling models. In plain words: it teaches an AI to make
images and videos **bigger and sharper** using your own photos.

- **No terminal, no Python, no config files.**
- **Sensible defaults** — the recommended choices are pre-selected and outlined in green.
- **Live feedback** — progress bar, live PSNR/SSIM graphs, and a log you can read.
- **It exports for you** — `.safetensors`, ONNX (fp32 + fp16), and ncnn for NERVE.
- **Inference built in** — upscale single images (with drag-and-drop and an A/B
  viewer) or whole videos (with audio preserved and optional deinterlacing).

> Built on the open-source [traiNNer-redux](https://github.com/the-database/traiNNer-redux)
> engine. The app sets everything up in its own folder; your system Python is never touched.

## The BODY model family

The app ships more than one kind of upscaler — the model pickers include
the whole family:

| Model | What it's for |
|---|---|
| **NERVE** | The lightweight realtime tier — fast upscaling up to big sizes |
| **HEART** | The offline quality tier — slower, best detail for photos |
| **PULSE / PULSE_fast** | Trains from paired LR/HR folders (needs clean pairs; no auto-degradation) |
| **T-NERVE** | Video specialist — a 13-frame temporal window, cut-safe, no ghosting |
| **D-NERVE** | Restoration for badly damaged images (heavy compression, noise, artifacts) |

- **Video with T-NERVE** — the Video window runs every model on a clip with
  audio kept. With T-NERVE it also applies the **motion-adaptive blend**
  (set **blend: Auto**): fast motion falls back to crisp single-frame
  results, calm scenes use the full temporal window — nothing smears.
- **Restoration with D-NERVE** — pick the `dnerve` arch for badly damaged
  inputs; it repairs at the input resolution instead of upscaling, with an
  optional color-match guard.
- **Export / Convert window** — turn any training checkpoint into
  `.safetensors`, ONNX fp32/fp16 (+ ncnn for NERVE) without training.
- **Existing runs** — the training window lists every run on disk with its
  checkpoints; resume a run, export one of its iterations, or archive it.

## Download

| Your system | Get |
|---|---|
| **Windows** | [BodyStudio-Setup.exe](https://github.com/Phhofm/heart-nerve_trainner/releases/latest/download/BodyStudio-Setup.exe) |
| **Linux** | [BodyStudio-linux-x86_64.tar.gz](https://github.com/Phhofm/heart-nerve_trainner/releases/latest/download/BodyStudio-linux-x86_64.tar.gz) |

**Linux** is a portable bundle — no install:

```bash
tar xzf BodyStudio-linux-x86_64.tar.gz
./BodyStudio/BodyStudio
```

If it complains about the Qt `xcb` plugin on a fresh Debian/Ubuntu:

```bash
sudo apt install libxcb-cursor0 libxkbcommon-x11-0 libxcb-icccm4 \
  libxcb-image0 libxcb-keysyms1 libxcb-render-util0
```

## Train your first model

1. **First run** → click **Set up**. It downloads PyTorch into the app's own folder
   (one time, ~2–3 GB). Your system is not modified.
2. **Choose your images** → point **HR folder** at a folder of good-quality images,
   or click **Download Lucid dataset** for free CC0 training data.
3. **Press Train** → keep the green defaults (**NERVE · 2× · Fidelity**).
   Watch the progress bar and the graphs. When it finishes, the model is exported
   automatically to the **Output folder**.

That's it. The next-step hint in the app always tells you what to do.

## Is my GPU supported?

- **NVIDIA** — recommended and fully supported (bf16 on RTX 30/40, fp16 on older cards).
- **CPU** — works, but training is very slow.
- **AMD / Intel Arc** — not supported yet (the training engine assumes CUDA).

No GPU is needed to *browse*, but training a useful model wants an NVIDIA card.

## What you get

| File | Use |
|---|---|
| `.safetensors` | Weights for PyTorch, chaiNNer, ComfyUI |
| `.onnx` (fp32/fp16) | Portable inference, TensorRT, ONNX Runtime |
| `.ncnn` (NERVE) | Lightweight/edge inference |

Profiles: **Fidelity** (clean, default), **Perceptual** (sharper textures), **Real-world**
(robust to blur/noise/JPEG). Advanced knobs live behind **Expert mode**.

## Troubleshooting

- **Out of memory** → the app automatically retries with a smaller patch/batch.
- **Training is slow** → check the GPU meter; close other GPU apps.
- **Something failed** → press **Get help / report**. It copies a friendly, plain-language
  report to your clipboard that you can paste into an AI assistant or a forum.
  Nothing is sent anywhere automatically.
- **App won't start on Linux** → install the xcb packages listed above.

## For developers

<details>
<summary><b>Build, test, and package</b></summary>

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,train]"

pytest -q          # 210+ tests (configs, inference, video, runs, GUI smoke)
python app.py      # launch the GUI
hnt detect         # print detected hardware
hnt selftest       # end-to-end: train → validate → save → export
```

- **CI** runs lint and the full test suite on every push and pull request
  (`.github/workflows/ci.yml`).
- **Releases** are built by `.github/workflows/build-release.yml` on a `v*` tag:
  portable Linux bundle + AppImage + Windows installer.
- The frozen app is a thin UI; training/export/inference run in the isolated venv.

Packaging:

```bash
python packaging/make_vendor.py --trainer /path/to/traiNNer-redux
bash packaging/linux/build_portable.sh
```

Layout: `hnt/` app (paths, hardware, presets, config, runner, exporter, UI),
`tests/` pytest suite, `docs/` website, `packaging/` installers, `packaging/vendor/`
pinned trainer.

</details>

## Credits

Made by **Philip Hofmann** — [GitHub](https://github.com/Phhofm) ·
[Hugging Face](https://huggingface.co/Phips).
Demos: [HEART](https://huggingface.co/spaces/Phips/heart) ·
[NERVE](https://huggingface.co/spaces/Phips/nerve) ·
[Converter](https://huggingface.co/spaces/Phips/nerve-convert).

MIT licensed. Built on [traiNNer-redux](https://github.com/the-database/traiNNer-redux).
