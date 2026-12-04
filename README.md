# EDWIN — Dynamic Expanding Window (`DESwinTransformer`) for Brain Tumor Detection

Research notebook implementing **EDWIN** (Expanding Dynamic-Window) ROI refinement and binary classification using a Vision Transformer backbone (`DESwinTransformer`, built on `torchvision.models.vit_b_16`) combined with OpenCV HSV/red-region contour localization for MRI brain tumor scans.

---

## Repository Contents

| File | Description |
| :--- | :--- |
| `DEswintesting.ipynb` | Google Colab / Jupyter evaluation notebook running `DESwinTransformer` inference on dynamic-spectrum highlighted MRI images (`highlighted_*` / `processed_*`), drawing bounding boxes around the largest detected tumor ROI, and exporting execution-time, memory usage, and prediction metrics to `performance_metrics.csv`. |

---

## Pipeline Overview

1. **Input Preprocessing:** Loads pre-highlighted brain MRI images (from the Dynamic Spectrum stage) and transforms them for Vision Transformer inference.
2. **DESwinTransformer Inference:** Runs `DESwinTransformer(num_classes=2)` on CUDA (or CPU fallback), recording per-image inference latency and memory usage.
3. **ROI Contour Localization:** Converts images to OpenCV format, masks highlighted red tumor regions, extracts contours, and draws a bounding box around the largest detected region (`processed_<filename>`).
4. **Metrics Export:** Aggregates `Image`, `Execution Time (seconds)`, `Memory Usage (MB)`, `Predicted Class`, and `Saved Output Image` into `performance_metrics.csv`.

---

## Tech Stack

`Python` · `PyTorch` · `Torchvision` · `OpenCV` · `NumPy` · `Pandas` · `Matplotlib` · `Google Colab`

---

## Related Repositories

- [`Early-Brain-Tumor-Detection`](https://github.com/ShreyanshX95/Early-Brain-Tumor-Detection) — Dynamic spectrum ROI highlighting scripts (`spectrum1.py`, `spectrum2.py`)
- [`brain-tumor-detection.github.io`](https://github.com/ShreyanshX95/brain-tumor-detection.github.io) — DS-SWIN project overview & benchmark showcase

---

## Author

**Shreyansh Kumar Basotia**  
B.Tech CSE, KIIT University (2022–2026) · `22053630@kiit.ac.in`
