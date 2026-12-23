"""Convert a boundary annotation of the Iowa Reference Algorithms (OCTExplorer) to the DOCTR format.

The Iowa Reference Algorithms save the twelve segmented surfaces of a volume in an XML file (*_Surfaces_*.xml).
This script keeps the nine boundaries of the dataset (GCL-IPL, OB_OPR and IB_RPE are dropped), removes crossings
between neighboring boundaries (see enforce_order) and writes
  <out>/boundaries.npy      zero-based axial voxel indices, shape (9, Ny, Nx), ordered from the inner to the outer retina
  <out>/layer_masks.nii.gz  label mask on the grid of the annotated image (oct_utils/boundaries2masks.py)
Positions beyond the axial extent of the volume are clipped to the last voxel.

The image is the volume that was annotated, i.e. data.nii.gz of SD-OCT or SELFF-OCT-preproc_v2.
The DOCTR annotations were made on these volumes, and converting their XML files gives the published boundaries.npy.

usage: python xml2nifti.py <Surfaces XML> <data.nii.gz> --out <output folder>
"""
import argparse
import os
import sys
import warnings
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "oct_utils"))
import boundaries2masks  # noqa: E402

# the twelve surfaces of the Iowa Reference Algorithms, as named in the XML file, from the inner to the outer retina
SURFACES = ["ILM (ILM)", "RNFL-GCL (RNFL-GCL)", "GCL-IPL (GCL-IPL)", "IPL-INL (IPL-INL)", "INL-OPL (INL-OPL)",
            "OPL-Henles fiber layer (OPL-HFL)", "Boundary of myoid and ellipsoid of inner segments (BMEIS)",
            "IS/OS junction (IS/OSJ)", "Inner boundary of OPR (IB_OPR)", "Outer boundary of OPR (OB_OPR)",
            "Inner boundary of RPE (IB_RPE)", "Outer boundary of RPE (OB_RPE)"]
# the nine boundaries of the dataset: ILM, RNFL-GCL, IPL-INL, INL-OPL, OPL-HFL, BMEIS, IS/OSJ, IB_OPR, OB_RPE
KEEP = [0, 1, 3, 4, 5, 6, 7, 8, 11]


def xml2boundaries(xml_file):
    """Boundaries (9, number of B-scans, number of A-scans) and the axial size of the volume stated in the XML file."""
    root = ElementTree.parse(xml_file).getroot()
    size = root.find("scan_characteristics/size")
    n_ascans, n_axial, n_bscans = (int(size.find(k).text) for k in ("x", "y", "z"))
    by_name = {s.find("name").text: s for s in root.findall("surface")}
    boundaries = []
    for name in SURFACES:
        y = np.array([[int(v.text) for v in b.findall("y")] for b in by_name[name].findall("bscan")], dtype=np.int64)
        if y.shape != (n_bscans, n_ascans):
            raise ValueError(f"{name}: {y.shape} positions, expected {(n_bscans, n_ascans)}")
        if y.max() >= n_axial:
            warnings.warn(f"{name}: position {y.max()} >= axial size {n_axial}, clipped")
            y = np.clip(y, 0, n_axial - 1)
        boundaries.append(y)
    return np.stack(boundaries)[KEEP], n_axial


def enforce_order(boundaries):
    """Removes crossings, i.e. A-scans in which a boundary lies below the next deeper boundary.

    Going from the outer to the inner retina, a boundary below the next deeper boundary is moved up onto it, and
    all boundaries above it are moved up by the same number of voxels, so that the inner layer thicknesses are kept.
    boundaries: (9, Ny, Nx) axial positions, ordered from the inner to the outer retina.
    """
    ordered = boundaries.copy()
    for k in range(len(boundaries) - 2, -1, -1):
        ordered[k] = ordered[k + 1] - np.maximum(boundaries[k + 1] - ordered[k], 0)
    return ordered


def convert(xml_file, image_file, out):
    boundaries, n_axial = xml2boundaries(xml_file)
    boundaries = enforce_order(boundaries)
    size, spacing, origin, direction = boundaries2masks.geometry_from_image(str(image_file))  # (Nx, Nz, Ny)
    if (size[0], size[1], size[2]) != (boundaries.shape[2], n_axial, boundaries.shape[1]):
        raise ValueError(f"{xml_file} describes a volume of {boundaries.shape[2]} x {n_axial} x {boundaries.shape[1]} "
                         f"voxels (x, z, y), but {image_file} has {size}")
    mask = sitk.GetImageFromArray(boundaries2masks.coords2segmentation(boundaries, n_axial))
    mask.SetSpacing(spacing)
    mask.SetOrigin(origin)
    mask.SetDirection(direction)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "boundaries.npy", boundaries)
    sitk.WriteImage(mask, str(out / "layer_masks.nii.gz"))
    return boundaries.shape


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xml", help="surfaces XML file of the Iowa Reference Algorithms")
    ap.add_argument("image", help="annotated volume (data.nii.gz), defines the grid of the label mask")
    ap.add_argument("--out", required=True, help="output folder for boundaries.npy and layer_masks.nii.gz")
    a = ap.parse_args()
    shape = convert(a.xml, a.image, a.out)
    print(f"{a.out}: boundaries.npy {shape}, layer_masks.nii.gz")
