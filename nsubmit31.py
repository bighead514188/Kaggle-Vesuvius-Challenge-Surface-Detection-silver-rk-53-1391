import os
import json
import shutil
import subprocess
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Optional, Tuple, List, Literal, Union

# =============================================================================
# TYPE DEFINITIONS
# =============================================================================

# Available epoch counts from nnUNet's built-in trainers
# These are pre-defined trainer classes in nnUNet - you cannot use arbitrary values
# See: nnunetv2/training/nnUNetTrainer/variants/training_length/nnUNetTrainer_Xepochs.py
Epochs = Literal[1, 5, 10, 20, 50, 100, 250, 500, 750, 1000, 2000, 4000, 8000]

# =============================================================================
# CONFIGURATION - MODIFY THESE FOR YOUR SETUP
# =============================================================================

# Competition data path (Kaggle dataset)
INPUT_DIR = Path("/kaggle/input/vesuvius-challenge-surface-detection")

# Pre-prepared nnUNet preprocessed dataset
# Upload your preprocessed data as a Kaggle dataset to skip the 1-2 hour preprocessing step
# Set to non-existent path to force fresh preprocessing
PREPARED_PREPROCESSED_PATH = Path("/kaggle/input/vesuvius-surface-nnunet-preprocessed")

# Working directories
WORKING_DIR = Path("/kaggle/temp")  # Large intermediate files (cleared between sessions)
OUTPUT_DIR = Path("/kaggle/working")  # Final outputs (persisted)

# nnUNet directory structure (follows nnUNet conventions)
NNUNET_BASE = WORKING_DIR / "nnUNet_data"
NNUNET_RAW = NNUNET_BASE / "nnUNet_raw"  # Small - uses symlinks to competition data
NNUNET_PREPROCESSED = NNUNET_BASE / "nnUNet_preprocessed"  # Large - can use pre-prepared dataset
NNUNET_RESULTS = OUTPUT_DIR / "nnUNet_results"  # Trained models go here (persisted)

# Dataset configuration
DATASET_ID = 100  # nnUNet dataset ID (arbitrary, just needs to be consistent)
DATASET_NAME = f"Dataset{DATASET_ID:03d}_VesuviusSurface"

# =============================================================================
# TRAINING CONFIGURATION
# =============================================================================

# Fold: 0-4 for 5-fold cross-validation, "all" for training on all data
# - Use "all" for final submission (faster, uses all training data)
# - Use 0-4 for model validation and ensembling
FOLD: Union[int, str] = "all"

# Configuration: determines network architecture and resolution
# - "2d": Fastest, processes slice-by-slice (good for quick experiments)
# - "3d_lowres": Fast, handles large volumes well (NOTE: creates predicted_next_stage for cascade)
# - "3d_fullres": Best quality, single-stage (RECOMMENDED)
# - "3d_cascade_fullres": Two-stage for very large volumes (slowest, uses 3d_lowres predictions)
CONFIGURATION = "3d_fullres"

# Planner: determines network architecture variant
# - "nnUNetPlanner": Standard U-Net encoder
# - "nnUNetPlannerResEncM": ResNet encoder, medium size (RECOMMENDED - often 1-2% better)
# - "nnUNetPlannerResEncL": ResNet encoder, large (more parameters, slower)
PLANNER = "nnUNetPlannerResEncM"
PLANS_NAME = "nnUNetResEncUNetLPlans"  # Must match planner (see reference table in header)

# Number of CPU workers for preprocessing and data preparation
NUM_WORKERS = os.cpu_count() or 4

# Epochs: Number of training epochs
# - None or 1000: Default full training
# - 50-100: Quick experiments
# - 250-500: Good balance (check progress.png to see if converged)
# Must be one of: 1, 5, 10, 20, 50, 100, 250, 500, 750, 1000, 2000, 4000, 8000
EPOCHS: Optional[Epochs] = None

# Command timeout in seconds (None for no timeout)
# Useful for Kaggle's 9-hour limit - set to e.g., 28800 (8 hours) to leave buffer
COMMAND_TIMEOUT: Optional[int] = None


def _get_gpu_count() -> int:
    """Get number of available CUDA GPUs."""
    try:
        import torch
        return torch.cuda.device_count() if torch.cuda.is_available() else 1
    except ImportError:
        return 0


# Number of GPUs for DDP training
# Auto-detected by default. Set to 1 to disable multi-GPU.
# NOTE: Multi-GPU DDP can sometimes hang in notebook environments.
# If training hangs, try num_gpus=1
NUM_GPUS: int = _get_gpu_count()


import scipy.ndimage as ndi
from skimage.morphology import remove_small_objects

import nibabel as nib
import numpy as np
import pandas as pd
import tifffile
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from scipy.ndimage import binary_fill_holes

def build_anisotropic_struct(z_radius: int, xy_radius: int):
    z, r = z_radius, xy_radius
    if z == 0 and r == 0:
        return None
    if z == 0 and r > 0:
        size = 2 * r + 1
        struct = np.zeros((1, size, size), dtype=bool)
        cy, cx = r, r
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dy * dy + dx * dx <= r * r:
                    struct[0, cy + dy, cx + dx] = True
        return struct
    if z > 0 and r == 0:
        struct = np.zeros((2 * z + 1, 1, 1), dtype=bool)
        struct[:, 0, 0] = True
        return struct
    depth = 2 * z + 1
    size = 2 * r + 1
    struct = np.zeros((depth, size, size), dtype=bool)
    cz, cy, cx = z, r, r
    for dz in range(-z, z + 1):
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dy * dy + dx * dx <= r * r:
                    struct[cz + dz, cy + dy, cx + dx] = True
    return struct


def topo_postprocess(
    probs,
    T_low=0.25,
    T_high=0.8,
    z_radius=3,
    xy_radius=2,
    dust_min_size=250,
):
    #print(use)
    #assert(False)
    strong = probs >= T_high
    weak   = probs >= T_low

    if not strong.any():
        return np.zeros_like(probs, dtype=np.uint8)

    struct_hyst = ndi.generate_binary_structure(3, 3)
    mask = ndi.binary_propagation(strong, mask=weak, structure=struct_hyst)

    if not mask.any():
        return np.zeros_like(probs, dtype=np.uint8)

    #for i in range(mask.shape[0]):
    #    mask[i] = binary_fill_holes(mask[i])

    if z_radius > 0 or xy_radius > 0:
        struct_close = build_anisotropic_struct(z_radius, xy_radius)
        if struct_close is not None:
            mask = ndi.binary_closing(mask, structure=struct_close)

    if dust_min_size > 0:
        mask = remove_small_objects(mask.astype(bool), min_size=dust_min_size)

    return mask.astype(np.uint8)




# def seeded_hysteresis_with_topology(
#     prob, pub_fg_bool,
#     T_low=0.50, T_high=0.9,
#     z_radius=3, xy_radius=2, dust_min_size=100
# ):
#     prob = np.asarray(prob, dtype=np.float32)
#     strong = prob >= float(T_high)
#     #print(sum(sum(sum(pub_fg_bool))))

#     # SAFE expansion: weak includes private weak OR public foreground
#     weak = (prob >= float(T_low)) | pub_fg_bool

#     if not strong.any():
#         strong = prob >= float(0.85)
#     if not strong.any():
#         strong = prob >= float(0.80)
#     if not strong.any():
#         strong = prob >= float(0.75)
#     if not strong.any():
#         return np.zeros_like(prob, dtype=np.uint8)

#     struct_hyst = ndi.generate_binary_structure(3, 3)
#     mask = ndi.binary_propagation(strong, mask=weak, structure=struct_hyst)

#     if not mask.any():
#         return np.zeros_like(prob, dtype=np.uint8)

#     for i in range(mask.shape[0]):
#         mask[i] = binary_fill_holes(mask[i])

#     struct_close = build_anisotropic_struct(z_radius, xy_radius)
#     if struct_close is not None:
#         mask = ndi.binary_closing(mask, structure=struct_close)

#     if int(dust_min_size) > 0:
#         mask = remove_small_objects(mask.astype(bool), min_size=int(dust_min_size))

#     return mask.astype(np.uint8)

def load_probabilities(npz_path: Path) -> np.ndarray:
    """
    Load probability maps from nnUNet inference.
    
    Only available if inference was run with save_probabilities=True.
    Shape: (num_classes, D, H, W) with float32 values in [0, 1].
    """
    data = np.load(npz_path)
    return data['probabilities']


def predictions_to_tiff(pred_dir: Path, output_dir: Path):
    """
    Convert nnUNet predictions to 3D TIFF files.
    
    nnUNet outputs:
    - .npz files with probability maps (if save_probabilities=True)
    - .tif files with predictions (our SimpleTiffIO format)
    - .pkl files with metadata
    
    This function:
    1. First tries to load .npz files and convert probabilities to binary predictions
    2. Falls back to .tif files if .npz not found
    3. Saves as uint8 TIFF (0=background, 1=surface)
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Try NPZ files first (probability maps)
    npz_files = list(pred_dir.glob("*.npz"))
    tif_files = list(pred_dir.glob("*.tif"))
    nii_files = list(pred_dir.glob("*.nii.gz"))
    
    if npz_files:
        print(f"Converting {len(npz_files)} NPZ probability files to TIFF...")
        for npz_path in tqdm(npz_files, desc="Converting to TIFF"):
            case_id = npz_path.stem
            # Load probabilities and take argmax to get class predictions
            probs = load_probabilities(npz_path)
            foreground_prob = probs[1]
            #pred = np.argmax(probs, axis=0).astype(np.uint8)==1
            #ped = seeded_hysteresis_with_topology(foreground_prob,pred)
            ped = topo_postprocess(foreground_prob)
            tifffile.imwrite(output_dir / f"{case_id}.tif", ped)
    elif tif_files:
        print(f"Copying {len(tif_files)} TIFF prediction files...")
        for tif_path in tqdm(tif_files, desc="Copying TIFF"):
            case_id = tif_path.stem
            # Load and ensure uint8
            pred = tifffile.imread(str(tif_path)).astype(np.uint8)
            tifffile.imwrite(output_dir / f"{case_id}.tif", pred)
    # Try NIfTI as last resort (legacy format)
    elif nii_files:
        print(f"Converting {len(nii_files)} NIfTI files to TIFF...")
        for nii_path in tqdm(nii_files, desc="Converting to TIFF"):
            case_id = nii_path.stem.replace(".nii", "")
            pred = load_nifti(nii_path).astype(np.uint8)
            tifffile.imwrite(output_dir / f"{case_id}.tif", pred)
    else:
        print(f"WARNING: No prediction files found in {pred_dir}")
        print(f"  Checked for: *.npz, *.tif, *.nii.gz")