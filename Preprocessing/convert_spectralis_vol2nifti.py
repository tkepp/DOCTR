"""
convert_spectralis_vol2nifti.py

Author: Marc Seibel
Description: Converts the original Heidelberg Spectralis .vol files to NIfTI,
preserving the original resolution and storing the voxel spacing (in mm) and
some metadata in the NIfTI header.

The raw .vol files are not part of the published DOCTR dataset. This script
documents how the SD-OCT `data.nii.gz` files were created.

Expected input layout:
    <RAW_DATA_DIR>/<SUBJECT>/Spectralis/<EYE>/<RESOLUTION>/data.vol
Output layout (same as the published dataset):
    <OUTPUT_DIR>/<SUBJECT>/<EYE>/SD-OCT/data.nii.gz

Usage:
    python convert_spectralis_vol2nifti.py LR --raw_dir <RAW_DATA_DIR> \
        --subjects_file <SUBJECTS_FILE> --out_dir <OUTPUT_DIR>
"""
import argparse
import os
import re

import eyepy as ep
import numpy as np
import SimpleITK as sitk

# Placeholders: replace with your own paths or pass them on the command line.
RAW_DATA_DIR = "/path/to/raw_data"          # folder with one sub-folder per subject
SUBJECTS_FILE = "/path/to/all_subjects.txt"  # one subject ID per line, e.g. 2 or 002
OUTPUT_DIR = "/path/to/output"


def read_subject_ids(subjects_file):
    """Reads one subject ID per line and returns them as integers."""
    with open(subjects_file) as f:
        lines = [line.strip() for line in f if line.strip()]
    return [int(re.sub(r"[\[\]',]", "", line)) for line in lines]


def get_files(raw_dir, subject_ids, resolution="LR"):
    """Lists the .vol file of each subject and eye."""
    files = []
    for sub_id in subject_ids:
        for eye in ["OD", "OS"]:
            fname = os.path.join(raw_dir, f"{sub_id:03d}", "Spectralis", eye, resolution, "data.vol")
            if not os.path.isfile(fname):
                raise FileNotFoundError(f"Missing .vol file: {fname}")
            files.append({"sub_id": f"{sub_id:03d}", "eye": eye, "fname": fname})
    return files


def convert(fname, sub_id, eye, resolution):
    """Reads one .vol file and returns it as a SimpleITK image."""
    data = ep.import_heyex_vol(fname)
    avg_quality = np.mean([el["quality"] for el in data.meta["bscan_meta"]])
    # Heyex stores the spacing in mm per voxel.
    spacing = np.array([data.meta["scale_x"], data.meta["scale_y"], data.meta["scale_z"]])
    # Reorient the volume into the orientation used in the dataset.
    volume = np.rot90(data.data, 2, (0, 2))[:, :, ::-1]

    image = sitk.GetImageFromArray(volume)
    image.SetSpacing(spacing.tolist())
    image.SetMetaData("device", f"spectralis_{resolution}")
    image.SetMetaData("subject_id", sub_id)
    image.SetMetaData("laterality", eye)
    image.SetMetaData("avg_quality", str(avg_quality))
    return image, spacing


def main(raw_dir, subjects_file, out_dir, resolution):
    files = get_files(raw_dir, read_subject_ids(subjects_file), resolution)
    spacings = []
    for entry in files:
        print("Input file:", entry["fname"])
        image, spacing = convert(entry["fname"], entry["sub_id"], entry["eye"], resolution)
        spacings.append(spacing)
        out_subdir = os.path.join(out_dir, entry["sub_id"], entry["eye"], "SD-OCT")
        os.makedirs(out_subdir, exist_ok=True)
        sitk.WriteImage(image, os.path.join(out_subdir, "data.nii.gz"))
    print("Average spacing (mm):", np.mean(spacings, axis=0))
    print("Median spacing (mm):", np.median(spacings, axis=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert Spectralis .vol files to NIfTI.")
    parser.add_argument("resolution", type=str, choices=["LR", "HR"], help="Scan protocol sub-folder")
    parser.add_argument("--raw_dir", type=str, default=RAW_DATA_DIR)
    parser.add_argument("--subjects_file", type=str, default=SUBJECTS_FILE)
    parser.add_argument("--out_dir", type=str, default=OUTPUT_DIR)
    args = parser.parse_args()
    main(args.raw_dir, args.subjects_file, args.out_dir, args.resolution)
