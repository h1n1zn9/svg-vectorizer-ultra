<div align="center">

# SVG Vectorizer Ultra

**Automatic Dual-Domain Pure-Vector SVG Engine — Cel-Shaded Illustrations & Photorealistic Continuous-Tone Artwork**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Pure SVG](https://img.shields.io/badge/Output-100%25%20Pure%20SVG-orange.svg)](#key-features)

[繁體中文](./README.md) | **English**

</div>

---

`vectorize_ultra.py` is a single-file, zero-hardcoding raster-to-vector engine. It automatically analyzes edge sharpness and Lab color distribution to route each image through either its **Cel-Lineart Engine (`cel`)** or **Continuous-Tone Engine (`photo`)**, emitting **100% native standard SVG geometry** — zero `<image>` bitmaps, zero `data:` URIs, and zero `<filter>` blur hacks.

## Visual Comparison (Original PNG vs. Ultra Pure SVG)

### 1. Cel-Shaded Illustration (Auto-detected `cel` mode)

<table>
  <thead>
    <tr>
      <th align="center">Original PNG (2.75 MB raster)</th>
      <th align="center">Ultra Pure SVG (124.7 KB, 396 paths)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center" width="50%">
        <img src="./examples/dragon_girl_orig.png" alt="Dragon Girl Original PNG" width="380"/>
      </td>
      <td align="center" width="50%">
        <img src="./examples/dragon_girl_ultra.svg" alt="Dragon Girl Ultra Pure SVG" width="380"/>
      </td>
    </tr>
  </tbody>
</table>

> Open [examples/dragon_girl_ultra.svg](./examples/dragon_girl_ultra.svg) directly in a browser and zoom to 800%: zero anti-aliasing crumbs along dark lineart, silky linear hair gradients, soft radial cheek blushes + `///` `//` hatch marks, intact Chinese-knot holes, dragon tail scales, and 0 px silhouette overflow/underflow.

### 2. Photorealistic / Continuous-Tone Art (Auto-detected `photo` mode)

<table>
  <thead>
    <tr>
      <th align="center">Original PNG (2.22 MB raster)</th>
      <th align="center">Ultra Pure SVG (947.9 KB, PSNR 32.73 dB)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center" width="50%">
        <img src="./examples/starlight_portrait_orig.png" alt="Starlight Portrait Original PNG" width="380"/>
      </td>
      <td align="center" width="50%">
        <img src="./examples/starlight_portrait_ultra.svg" alt="Starlight Portrait Ultra Pure SVG" width="380"/>
      </td>
    </tr>
  </tbody>
</table>

> Open [examples/starlight_portrait_ultra.svg](./examples/starlight_portrait_ultra.svg) to inspect facial shading, eyelashes, metallic star accessories, and smooth skin tones — built purely from native Bezier paths and gradients.

---

## Key Features

- **100% Pure Standard SVG**: Uses only native `<path>`, `<ellipse>`, `<circle>`, `<linearGradient>`, `<radialGradient>`, and `<clipPath>` elements — zero raster embeddings or SVG filter effects.
- **Automatic Dual-Domain Routing**: Detects crisp lineart/compact palettes (`cel`) vs. continuous-tone imagery (`photo`) automatically, with optional `--mode` manual override.
- **4/3/2-DOF Semi-Constrained G1 Cubic Bezier Fitting & Zero-Drift Span Merging**: Keeps corner tangents free for longer spans while enforcing exact G1 continuity at smooth splits, verifying merged curves directly against the true subpixel polyline to minimize anchors with zero shrinkage.
- **Collinear Anti-Aliasing Sliver Elimination & Tuck-Under Planar Overlap (`cel`)**: Strips 1–2 px gray AA slivers clinging to dark ink lines and seals non-dark sibling boundaries by tucking the lower fill 0.55 px underneath the upper sibling (endpoints strictly pinned) — **0 extra seam-stroke paths**, crack-free on light/dark/transparent backgrounds, and clean editable layers in Illustrator, Figma, and Inkscape.
- **Multi-Scale Continuous-Tone Engine (`photo`)**: Combines O(1) 16-moment affine RGB plane RAG, optimal per-region 2D gradients, dual-scale soft radial shading, cross-seam transition softening, and Playwright Chromium closed-loop residual Bezier detail synthesis (gracefully degrades to structural + soft-shaded SVG if Chromium is unavailable).

---

## Benchmarks (Chromium 1× Native Render Verification)

| Image / Vectorizer | File Size | Paths (Seam Strokes) | Total Anchors (`L` segs) | PSNR / FG | SSIM | Mean ΔE | Overflow / Underflow | Chamfer Dist. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dragon Girl (Commercial Vectorizer Baseline) | 131.0 KB | 473 (0) | 3,886 (742) | 28.55 / 25.09 dB | 0.97380 | 3.93 | 119 / 164 px | 0.266 / 0.233 |
| **Dragon Girl (SVG Vectorizer Ultra)** | **124.7 KB** | **396 (0)** | **4,220 (663)** | **30.42 / 26.60 dB** | **0.97980** | **3.17** | **0 / 0 px** | **0.204 / 0.209** |
| **Starlight Portrait (Ultra `photo`)** | **947.9 KB** | **6,150 (0)** | **55,593 (18,760)** | **32.73 dB** (Face **32.49 dB**) | **0.90019** | **2.28** | — | — |

---

## Quick Start

### 1. Install Dependencies

Use Python 3.10 or newer. Install the core dependencies with `python -m pip install -r requirements.txt` or install the modules from `pyproject.toml` with `python -m pip install .`. For photo refinement, run both commands below.

```bash
python -m pip install ".[photo]"
python -m playwright install chromium
```

> **Note**: `playwright` is only required for the closed-loop residual refinement pass in `photo` mode. Without Chromium (or in `cel` mode), `vectorize_ultra.py` runs cleanly and outputs the full structural + soft-shaded pure SVG without crashing.

### 2. Run Vectorization

```bash
# Auto-detect domain (cel / photo) and vectorize
python vectorize_ultra.py input.png output.svg

# Omit output path to default to input_ultra.svg
python vectorize_ultra.py input.png

# Override domain manually
python vectorize_ultra.py illustration.png out.svg --mode cel
python vectorize_ultra.py portrait.png out.svg --mode photo
```

### Desktop batches, tests and Windows builds

Run `python ultra_gui.py` with Tkinter installed. Select multiple files or drop them on Windows, choose a mode and output folder, then start the batch. Duplicate names get numbered suffixes. Cancel skips queued files. Chromium starts on demand for photo refinement. The CLI accepts `--max-pixels 16000000` to set the input limit.

Run `python -m unittest discover -s tests -v` from the repository root.

To package on Windows x64, run `python -m pip install ".[photo,build]"`, then `python -m playwright install chromium` and `.\build_ultra.ps1` in PowerShell. The script bundles the Chromium headless shell from the default Playwright cache and replaces `Ultra.exe` in the project root.

---

## Pipeline Overview

```mermaid
flowchart LR
    A["Input Raster (PNG / JPG / RGBA)"] --> B{"Auto Domain Classifier"}
    B -->|"Cel / Lineart / Logo"| C["2x Supersampling + AA Unmix<br/>Lab K-Means++ & RAG"]
    C --> D["Smooth Interior Merge + AA Sliver Cleanup<br/>Non-Shrinking Corner-Preserving Taubin Fairing"]
    D --> E["G1 Bezier Fitting + Tuck-Under Overlap<br/>Linear Gradients + Soft Radial Blushes"]
    B -->|"Photo / Painterly / 3D"| F["Saliency SLIC + Variance Sub-Split<br/>O(1) 16-Moment Affine Plane RAG"]
    F --> G["Shared G1 Bezier Mesh + 2D Gradients<br/>Dual-Scale Soft Radial Shading"]
    G --> H["Chromium Closed-Loop Feedback<br/>Soft Transitions + Smooth Bezier Details"]
    E --> I["100% Pure Standard SVG"]
    H --> I
```

---

## License

- **Source Code**: The entire project, including the CLI, GUI, tests, build scripts and documentation, is licensed under the [MIT License](./LICENSE).
- **Sample Assets**: All sample source images in `examples/` are AI-generated and, together with the showcase SVGs, are provided solely for visual demonstration and benchmarking purposes; they are not covered by the MIT code license.
