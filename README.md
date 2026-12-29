<div align="center">

# ⏻ matrix-webcam

![Concept art: A person at a webcam dissolves into falling green code on a wall of terminal light.](docs/concept-art.svg)

**Your webcam, but make it the Matrix.**

[![PyPI](https://badge.fury.io/py/matrix-webcam.svg)](https://badge.fury.io/py/matrix-webcam)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

![matrix-webcam demo](doc/matrix-webcam02.gif)

</div>

---

`matrix-webcam` grabs frames from your webcam, uses on-device person
segmentation to cut out everyone except you, and paints the result as
cascading green characters — all inside a regular terminal window. It is a
single-file Python program with no servers, accounts, or network calls after
setup.

![matrix-webcam Architecture](docs/architecture.svg)

<details>
<summary>Technical Architecture &amp; Audit Flowchart (Mermaid)</summary>

```mermaid
flowchart TB
    subgraph Entry["1. Entry & Interface (Python)"]
        UI["pyproject.toml, requirements.txt"]
    end
    subgraph Core["2. Audited Code Modules"]
        Logic["_Segmenter, segment, close, download_model"]
    end
    subgraph Data["3. State, Assets & Integrations"]
        Store["Local Runtime"]
        Audit["[AUDIT] No CI/CD workflow (.github/workflows)"]
    end
    UI -->|"Invokes / Events"| Logic
    Logic -->|"Reads / Writes"| Store
    Logic -.->|"Audit Finding"| Audit
```

</details>

## ⚡ Quick start

```bash
pip install matrix-webcam
matrix-webcam
```

Prefer the source tree?

```bash
cd matrix-webcam
pip install -e .
matrix-webcam
```

> 💡 Shrink the font — the denser the grid, the better it looks.

The initial launch pulls down a ~250 KB segmentation model into the per-user
cache (`~/Library/Caches/matrix-webcam` on macOS). Once cached, everything is
offline.

## 🎛️ Options

| Flag | Default | Purpose |
|---|---|---|
| `-d`, `--device` | `0` | Select a webcam when several are attached |
| `-l`, `--letters` | `2` | Characters emitted per tick |
| `-p`, `--probability` | `5` | `1/p` decay chance for each stream per tick |
| `-u`, `--updates-per-second` | `15` | Simulation tick rate |
| `-m`, `--model` | auto | Custom `.tflite` segmenter path |
| `-n`, `--no-segmentation` | off | Skip masking; render every pixel |

**Exit:** `ESC`, `q`, or `Ctrl+C`.

## 🧠 Under the hood

```
webcam ──▶ OpenCV frame ──▶ MediaPipe person mask ──▶ grayscale ──▶ glyph ramp
                                     │
                                     └── background pixels → black
```

The pipeline per frame:

1. **Grab** — `cv2.VideoCapture` yields a BGR image.
2. **Isolate** — MediaPipe `ImageSegmenter` (selfie segmenter, TFLite)
   returns a confidence mask; non-person pixels are zeroed.
3. **Map** — luminance is bucketed into `" @#$%?*+;:,."`.
4. **Overlay** — a stochastic "rain" layer of random glyphs streams
   downward, spawning at random columns and dying off probabilistically.

Segmentation and rendering both happen locally on the CPU.

## 📹 Broadcasting it as a webcam

To show the effect to other people, mirror the terminal into a virtual
camera device.

<details>
<summary><b>Windows / macOS — OBS Studio</b></summary>

1. Install [OBS Studio](https://obsproject.com/) — virtual camera support is
   built in since v26.
2. Add a **Window Capture** source for the terminal running
   `matrix-webcam`.
3. Enable the virtual camera and choose it inside Teams / Zoom / Skype.

</details>

<details>
<summary><b>Linux — v4l2loopback + GStreamer</b></summary>

```bash
# 1. Kernel module for virtual V4L2 devices
sudo apt install -y v4l2loopback-dkms v4l2loopback-utils

# 2. Create the device (exclusive_caps + YUY2 needed by Chromium)
sudo modprobe v4l2loopback devices=1 video_nr=42 \
    card_label="Virtual Camera" exclusive_caps=1 max_buffers=2

# 3. Terminal window id
xdotool getactivewindow   # e.g. 79869947

# 4. Launch matrix-webcam in that window, then pipe it out:
gst-launch-1.0 ximagesrc xid=79869947 \
    ! video/x-raw,framerate=30/1 \
    ! videoconvert ! video/x-raw,format=YUY2 \
    ! v4l2sink device=/dev/video42
```

Pick "Virtual Camera" in Chromium/Teams — done.

</details>

## 🛠️ Hacking on it

**Python 3.10+** required; MediaPipe publishes wheels for 3.10–3.13.

```bash
python3 -m venv venv && source venv/bin/activate
pip install -e ".[dev,deploy]"
pre-commit install
```

| Task | Command |
|---|---|
| Test | `pytest` |
| Lint | `pylint matrix_webcam tests` |
| Format | `black matrix_webcam tests` |
| Type-check | `mypy matrix_webcam` |
| Build | `python -m build` |

Layout:

```
matrix_webcam/__main__.py   # capture → segment → ASCII → rain, all in one file
tests/test_main.py          # unit tests for the pure helpers
pyproject.toml              # metadata, dependencies, tool settings
```

## CLI Entry Point (`pyproject.toml`)

Installed via `pip install .` (or `pip install -e .`), `pyproject.toml` exposes the `matrix-webcam` console script (`matrix_webcam.__main__:main`):

```bash
matrix-webcam --help
```
