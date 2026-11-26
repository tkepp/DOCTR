"""Step 4 of the pipeline (see README.md): post-process the nnU-Net predictions and extract the boundaries.

Per predicted label mask (axes y, z, x as read by SimpleITK; labels 0-9):
  1. the top row is set to 0 (vitreous) and the bottom row to 9 (below OB_RPE),
  2. only the largest connected component of each label is kept,
  3. along each A-scan the labels are made monotonically increasing in steps of at most 1,
  4. labels missing in an A-scan are inserted at its lower end, so that every boundary is defined,
  5. boundary k (k = 1..9) is the first axial index with label k.
Writes <prediction folder>/fixed_segs/DOCTR_<sub>_<eye>.nii.gz and <prediction folder>/boundaries/DOCTR_<sub>_<eye>.npy
(shape (9, y, x)).

usage: python postprocess.py <prediction folder>
"""
import argparse
from pathlib import Path

import numba
import numpy as np
import SimpleITK as sitk
from numba import jit, prange
from scipy import ndimage

NUM_LABELS = 10  # labels 0..9: vitreous, 8 retinal regions, tissue below OB_RPE


@jit(nopython=True, parallel=True)
def extract_layer_coordinates_numba(seg_data, num_layers=9):
    """Axial index of the first voxel of label k (k = 1..num_layers) in each A-scan, -1 if absent."""
    X, Y, Z = seg_data.shape
    layer_coordinates = np.full((num_layers, X, Z), -1, dtype=np.int32)
    for i in prange(X):
        for j in prange(Z):
            for class_id in range(1, num_layers + 1):
                for y in range(Y):
                    if seg_data[i, y, j] == class_id:
                        layer_coordinates[class_id - 1, i, j] = y
                        break
    return layer_coordinates


@jit(nopython=True)
def process_seg_data_numba(seg_data):
    """Top row 0; along each A-scan, labels increase monotonically with steps of at most 1."""
    X, Y, Z = seg_data.shape
    for i in range(X):
        for j in range(Z):
            seg_data[i, 0, j] = 0
    for i in range(X):
        for j in range(Z):
            for y in range(1, Y):
                if seg_data[i, y, j] - seg_data[i, y - 1, j] > 1:
                    seg_data[i, y, j] = seg_data[i, y - 1, j] + 1
            for y in range(1, Y):
                if seg_data[i, y, j] < seg_data[i, y - 1, j]:
                    seg_data[i, y, j] = seg_data[i, y - 1, j]
    return seg_data


@jit(nopython=True)
def ensure_all_layers_present_numba(seg_data, num_layers=10):
    """Insert labels missing in an A-scan at its lower end (highest label lowest)."""
    X, Y, Z = seg_data.shape
    for i in range(X):
        for j in range(Z):
            present_classes = np.zeros(num_layers, dtype=numba.boolean)
            for y in range(Y):
                class_val = seg_data[i, y, j]
                if 0 <= class_val < num_layers:
                    present_classes[class_val] = True
            bottom_idx = Y - 1
            for class_id in range(num_layers - 1, 0, -1):
                if not present_classes[class_id]:
                    seg_data[i, bottom_idx, j] = class_id
                    bottom_idx -= 1
    return seg_data


def keep_largest_components(seg_data, num_labels=NUM_LABELS):
    """Keep only the largest connected component (connectivity 1) of each label, other voxels become 0."""
    out = np.zeros_like(seg_data)
    for class_id in range(num_labels):
        labeled, num_components = ndimage.label((seg_data == class_id).astype(np.int32))
        if num_components == 0:
            continue
        counts = np.bincount(labeled.ravel(), minlength=num_components + 1)
        out[labeled == np.argmax(counts[1:]) + 1] = class_id
    return out


def postprocess_file(fname, result_path, num_labels=NUM_LABELS):
    seg = sitk.ReadImage(str(fname))
    seg_data = sitk.GetArrayFromImage(seg).astype(np.int32)
    seg_data[:, 0, :] = 0
    seg_data[:, -1, :] = num_labels - 1
    seg_data = keep_largest_components(seg_data, num_labels)
    seg_data[:, 0, :] = 0
    seg_data[:, -1, :] = num_labels - 1
    seg_data = process_seg_data_numba(seg_data)
    seg_data = ensure_all_layers_present_numba(seg_data, num_labels)

    fixed_seg = sitk.GetImageFromArray(seg_data)
    fixed_seg.CopyInformation(seg)
    sitk.WriteImage(fixed_seg, str(result_path / "fixed_segs" / fname.name))
    boundaries = extract_layer_coordinates_numba(seg_data, num_layers=num_labels - 1)
    np.save(result_path / "boundaries" / fname.name.replace(".nii.gz", ".npy"), boundaries)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions", type=Path, help="folder with the nnU-Net predictions DOCTR_<sub>_<eye>.nii.gz")
    a = ap.parse_args()
    (a.predictions / "fixed_segs").mkdir(exist_ok=True)
    (a.predictions / "boundaries").mkdir(exist_ok=True)
    files = sorted(a.predictions.glob("DOCTR_*.nii.gz"))
    for i, fname in enumerate(files, 1):
        postprocess_file(fname, a.predictions)
        print(f"{i}/{len(files)} {fname.name}", flush=True)
