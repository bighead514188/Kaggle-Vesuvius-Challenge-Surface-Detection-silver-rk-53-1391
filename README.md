<p align="center">
  <img src="https://img.shields.io/badge/Kaggle-Silver%20Medal%20🥈-5C7CFA?style=for-the-badge&logo=kaggle" alt="Kaggle Silver">
  <img src="https://img.shields.io/badge/Rank-53%2F1391%20(Top%203.8%25)-brightgreen?style=for-the-badge" alt="Rank 53/1391">
</p>

<h1 align="center">Vesuvius Challenge — Ink Detection</h1>

<p align="center"><strong>nnUNet v2 + 3D Residual Encoder U-Net for CT Scroll Surface Segmentation</strong></p>

---

## 📖 Overview

This repository contains my silver-medal solution for the [Vesuvius Challenge - Ink Detection](https://www.kaggle.com/competitions/vesuvius-challenge-ink-detection) competition on Kaggle. The goal is to segment ink traces from 3D X-ray micro-CT scans of the Herculaneum scrolls — carbonized papyri buried by the eruption of Mount Vesuvius in 79 AD.

**🏅 Silver Medal | Rank 53 out of 1,391 teams (Top ~3.8%)**

## 🧠 Approach

| Component | Details |
|-----------|---------|
| **Framework** | [nnUNet v2](https://github.com/MIC-DKFZ/nnUNet) — self-configuring semantic segmentation |
| **Architecture** | Residual Encoder U-Net (ResEncUNetM / ResEncUNetL) |
| **Configuration** | `3d_fullres` single-stage, input size 320×314×314 |
| **Hardware** | 2× NVIDIA T4 (16 GB) on Kaggle |
| **Training** | 1,000 epochs, DDP multi-GPU, Batch Dice + CE loss |
| **Preprocessing** | CTNormalization, no resampling (preserves native 1μm³ resolution) |
| **Postprocessing** | Hysteresis thresholding + anisotropic morphological closing + small-object removal |

## 🔬 Postprocessing Pipeline

The `topo_postprocess` function applies a three-stage cleanup tailored to the anisotropic nature of CT volumes:

1. **Hysteresis Thresholding** — Strong seeds at `T_high=0.8` are propagated through weak voxels (`T_low=0.25`) via 3D binary propagation, ensuring connected ink traces are captured while suppressing noise.
2. **Anisotropic Closing** — Applies a closing operation with `z_radius=3`, `xy_radius=2` to fill gaps in the Z direction without over-smoothing in-plane details.
3. **Small-Object Removal** — Removes connected components smaller than 250 voxels to eliminate isolated false positives.

## 📁 Repository Structure

```
├── README.md
├── nsubmit31.py                                      # Main pipeline script
├── fork-of-fork-of-fork-of-surface-nnunet-training.ipynb  # Kaggle notebook
├── dataset.json                                      # nnUNet dataset metadata
├── dataset_fingerprint.json                          # Dataset intensity fingerprints
├── plans.json                                        # nnUNet planner configuration
└── 文件说明.txt                                        # File description (Chinese)
```

### `nsubmit31.py`

The core pipeline script supporting the full workflow:

- **Data Preparation** — Converts Kaggle competition TIFFs into nnUNet-compatible format with symlinks
- **Preprocessing** — Runs nnUNet preprocessing (or skips it via pre-prepared dataset)
- **Training** — Launches nnUNet training with configurable fold, configuration, epochs, and GPU count
- **Inference** — Runs nnUNet prediction with optional probability map saving
- **Postprocessing** — Converts probability maps to binary masks via `topo_postprocess`
- **Submission** — Packages predictions into Kaggle-compliant ZIP

Key configuration options (editable at the top of the script):

```python
FOLD = "all"                # "all" for final, 0-4 for cross-validation
CONFIGURATION = "3d_fullres" # 2d | 3d_lowres | 3d_fullres | 3d_cascade_fullres
PLANNER = "nnUNetPlannerResEncM"
EPOCHS = None               # None = 1000 (default)
NUM_GPUS = auto             # Auto-detect or set manually
```

## 🚀 How to Reproduce

1. Create a Kaggle notebook with GPU (T4×2 recommended) and internet off.
2. Attach the competition dataset (`vesuvius-challenge-surface-detection`).
3. Upload `nsubmit31.py` and the nnUNet config files (`dataset.json`, `plans.json`, `dataset_fingerprint.json`).
4. Run the pipeline:

```python
# Full training + inference
full_pipeline()

# Inference only (with pre-trained weights)
full_pipeline(do_preprocess=False, do_train=False, model_path="/path/to/checkpoint.pth")
```

> ⚠️ Full training takes ~8–9 hours on 2× T4. The preprocessed dataset is large (~200 GB); uploading it as a Kaggle dataset can save 1–2 hours per run.

## 📊 nnUNet Configuration

| Parameter | Value |
|-----------|-------|
| Dataset ID | 100 (`Dataset100_VesuviusSurface`) |
| Training Samples | 786 |
| Modality | CT (8-bit, 0–255) |
| Classes | 0: background, 1: surface |
| Normalization | CTNormalization (foreground percentile-based) |
| 2D Patch Size | 320×320 |
| 3D Patch Size | 80×192×192 |
| 3D LowRes Patch Size | 128×128×128 |

## 📚 References

- **Base Notebook**: [surface-nnunet-training-inference-with-2xt4](https://www.kaggle.com/code/jirkaborovec/surface-nnunet-training-inference-with-2xt4) by Jiří Borovec
- **nnUNet v2**: [MIC-DKFZ/nnUNet](https://github.com/MIC-DKFZ/nnUNet)
- **Vesuvius Challenge**: [scrollprize.org](https://scrollprize.org/)

## 📄 License

MIT
