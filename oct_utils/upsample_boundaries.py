"""
upsample_boundaries.py

Author: msseibel
Description: Transfers the SELFF-OCT annotations from the second pre-processing
stage (SELFF-OCT-preproc_v2, lateral spacing 11.7 um) to the grid of the first
stage (SELFF-OCT-preproc_v1, lateral spacing 2.5215 x 3.39128 um) and converts
them to segmentation masks.

Works directly on the published DOCTR folder layout:
    <input_dir>/<SUBJECT>/<EYE>/SELFF-OCT-preproc_v2/boundaries.npy   (read)
    <output_dir>/<SUBJECT>/<EYE>/SELFF-OCT-preproc_v1/boundaries.npy  (written)
    <output_dir>/<SUBJECT>/<EYE>/SELFF-OCT-preproc_v1/layer_masks.nii.gz (written)

Usage:
    python upsample_boundaries.py <DOCTR_DIR> --output_dir <OUTPUT_DIR>
"""

import argparse
import os
import sys

import numpy as np
from scipy import ndimage

# Allow running this file directly (python upsample_boundaries.py) or as a module.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import boundaries2masks  # noqa: E402

SRC_SPACING = (11.7, 5.6391, 11.7)          # SELFF-OCT-preproc_v2 (= Spectralis lateral spacing)
TGT_SPACING = (2.5215, 5.6391, 3.39128)     # SELFF-OCT-preproc_v1


def upsample(bnds):
    """Resamples boundaries of shape (9, 209, 276) to the v1 grid (9, 720, 1280)."""
    max_before = np.max(bnds)
    # The 0.01 terms make sure that we land on the correct output size.
    zoom = ((SRC_SPACING[2] - 0.01) / TGT_SPACING[2], (SRC_SPACING[0] - 0.01) / TGT_SPACING[0])
    bnds_rescaled = [ndimage.zoom(bnds[i].astype(float), zoom=zoom, order=2, mode="mirror") for i in range(bnds.shape[0])]
    bnds_rescaled = np.round(np.stack(bnds_rescaled, axis=0)).astype(np.uint8)
    assert np.max(bnds_rescaled) <= max_before + 1.0, "Upsampling increased the maximum value beyond the expected range."
    return bnds_rescaled


def main(input_dir, output_dir, subjects=None):
    if subjects is None:
        subjects = sorted(s for s in os.listdir(input_dir) if s.isdigit())
    num_written = 0
    for subject in subjects:
        for eye in ["OD", "OS"]:
            src = os.path.join(input_dir, subject, eye, "SELFF-OCT-preproc_v2", "boundaries.npy")
            if not os.path.isfile(src):
                continue
            dst_dir = os.path.join(output_dir, subject, eye, "SELFF-OCT-preproc_v1")
            os.makedirs(dst_dir, exist_ok=True)
            np.save(os.path.join(dst_dir, "boundaries.npy"), upsample(np.load(src)))
            # Uses dst_dir/data.nii.gz for the geometry if present, otherwise the nominal v1 geometry.
            boundaries2masks.convert_file(dst_dir, "boundaries.npy")
            num_written += 1
    print(f"Upsampled the boundaries of {num_written} eyes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Upsample SELFF-OCT boundaries from preproc_v2 to preproc_v1 and convert them to masks.")
    parser.add_argument("input_dir", type=str, help="Root of the DOCTR dataset (contains the subject folders).")
    parser.add_argument("--output_dir", type=str, default=None, help="Output root (default: input_dir, i.e. write next to the data).")
    parser.add_argument("--subjects", nargs="+", help="Optional list of subject IDs, e.g. 002 003")
    args = parser.parse_args()
    main(args.input_dir, args.output_dir or args.input_dir, args.subjects)
