"""
boundaries2masks.py

Author: msseibel
Description: Convert stored boundary coordinates to segmentation masks and
write them out as NIfTI images.
"""

import argparse
import os
import SimpleITK as sitk
import numpy as np
from tqdm import tqdm

def coords2segmentation(coords, num_enface_scans=200):
    """
    Converts coordinates of surfaces to segmentation map.
    coords: np.ndarray of shape (num_layers, num_enface_scans) or (num_layers, num_z, num_x)
    num_enface_scans: number of enface scans, usually 200
    Returns:
    - segmentation: np.ndarray of shape (num_enface_scans, num_x) or (num_enface_scans, num_z, num_x)
    """
    # fills area between two surfaces with a label
    if not type(coords) == np.ndarray:
        import torch
        if type(coords) == torch.Tensor:
            coords = coords.numpy().astype(int)
    coords = np.round(coords).astype(int)
    segmentation = np.zeros((num_enface_scans, *coords.shape[1:]))
    #print('Segmentation shape: ', segmentation.shape)
    rows = np.arange(num_enface_scans) # indices from 0 to num_enface_scans - 1
    if coords.ndim == 2:
        rows = rows.reshape(-1, 1) # 2D case, coords should be (num_layers, width)
    elif coords.ndim == 3:
        rows = rows.reshape(-1, 1, 1) # 3D case, coords should be (num_layers, num_z, num_x)
    else:
        raise ValueError(f"Unsupported coords shape: {coords.shape}. Expected 2D (num_layers, width) or 3D array (num_layers, width, depth).")
    
    
    n_bounds = coords.shape[0]
    for bound in np.arange(1, n_bounds):
        y_pos1 = coords[bound-1]
        y_pos2 = coords[bound]
        
        # Use broadcasting to create masks where each column has its specific range
        mask = (rows >= y_pos1) & (rows < y_pos2)
        segmentation[mask] = bound
        
    mask_choroid = rows >= y_pos2
    segmentation[mask_choroid] = bound + 1
    segmentation = np.transpose(segmentation, (1, 0)) if coords.ndim == 2 else np.transpose(segmentation, (1, 0, 2))
    segmentation = segmentation.astype(np.uint8)
    return segmentation

# Nominal geometry per boundary shape (num_layers, num_z, num_x), used only when no
# data.nii.gz sits next to the boundaries (e.g. upsample_boundaries.py writes the
# upsampled SELFF-OCT-preproc_v1 boundaries before any image is there).
# The lateral spacings are nominal: on Spectralis (SD-OCT) the true lateral spacing
# depends on the eye's axial length and differs per subject and eye, so prefer the
# spacing of the accompanying image whenever it is available.
NOMINAL_GEOMETRY = {
    (209, 276):  (200, (0.0117, 0.0056391, 0.0117)),  # spacing in mm
    (512, 512):  (496, (0.0117, 0.00387, 0.0117)),
    (720, 1280): (200, (0.0025215, 0.0056391, 0.00339128)),
}

def geometry_from_image(image_path):
    """
    Reads the geometry a segmentation mask has to share with its image.
    Returns (size, spacing, origin, direction) in sitk (x, y, z) order, so the image's
    axial extent - the number of enface scans - is size[1].
    """
    reader = sitk.ImageFileReader()
    reader.SetFileName(image_path)
    reader.ReadImageInformation()
    return reader.GetSize(), reader.GetSpacing(), reader.GetOrigin(), reader.GetDirection()

def convert_file(root, file):
    """
    Converts root/file (boundaries*.npy) to root/layer_masks*.nii.gz.
    Returns True if the nominal geometry had to be used (no data.nii.gz next to it).
    """
    bnds = np.load(os.path.join(root, file))
    shape = bnds.shape

    # The mask has to be defined on exactly the grid of the image it segments, so
    # take the geometry from that image and fall back to the nominal values only
    # if it is not there.
    data_path = os.path.join(root, "data.nii.gz")
    origin, direction = None, None
    if os.path.exists(data_path):
        expected_size, spacing, origin, direction = geometry_from_image(data_path)
    elif shape[1:] in NOMINAL_GEOMETRY:
        num_enface_scans, spacing = NOMINAL_GEOMETRY[shape[1:]]
        expected_size = (shape[2], num_enface_scans, shape[1])
    else:
        raise ValueError(f"No data.nii.gz in {root} and unexpected shape of boundaries: {shape}. \
            Expected (num_layers, 209, 276) or (num_layers, 512, 512) or (num_layers, 720, 1280) .")

    seg = coords2segmentation(bnds, expected_size[1])
    sitk_img = sitk.GetImageFromArray(seg)
    if sitk_img.GetSize() != expected_size:
        raise ValueError(f"Mask of {os.path.join(root, file)} has size {sitk_img.GetSize()}, \
            but it has to lie on the grid of {data_path if origin is not None else 'the nominal geometry'}, which is {expected_size}.")
    sitk_img.SetSpacing(spacing)
    if origin is not None:
        sitk_img.SetOrigin(origin)
        sitk_img.SetDirection(direction)
    sitk.WriteImage(sitk_img, os.path.join(root, file.replace("boundaries", "layer_masks").replace(".npy", ".nii.gz")))
    return origin is None


def iterate(src_dir):
    num_files_processed = 0
    num_files_nominal = 0

    npy_files = []
    for root, dirs, files in os.walk(src_dir):
        for file in files:
            if file.startswith("boundaries") and file.endswith(".npy"):
                npy_files.append((root, file))

    for root, file in tqdm(npy_files, desc="Converting boundaries", unit="file"):
        num_files_nominal += convert_file(root, file)
        num_files_processed += 1
    print(f"Total files processed: {num_files_processed}")
    if num_files_nominal:
        print(f"Of these, {num_files_nominal} used nominal spacing because no data.nii.gz was found next to the boundaries.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert boundaries to segmentation masks.")
    parser.add_argument("src_dir", type=str, help="Source directory containing boundaries.")
    args = parser.parse_args()
    print(f"Converting boundaries to segmentation masks in directory: {args.src_dir}")
    iterate(args.src_dir)