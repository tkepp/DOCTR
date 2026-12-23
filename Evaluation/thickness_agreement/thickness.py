"""Step 1 of the thickness agreement (Technical Validation, "Cross-device consistency of retinal thickness measurements"): retinal thicknesses of SD-OCT and SELFF-OCT in the central
1-mm subfield, measured along the surface normal of the deeper boundary.

Per eye and device:
  * fovea center: minimum of the retinal thickness map (OB_RPE - ILM) after removing a fitted 2nd-order polynomial,
  * evaluation region: circle with a diameter of exactly 1 mm (radius 500 um) around the fovea center. The square of
    A-scans that contains this circle is cut out of the volume, its half side in A-scans follows from the lateral spacing
    of the volume (44 A-scans at 11.7 um),
  * eyes whose square does not fit into the volume of either device are excluded (both devices),
    participant 044 is excluded (no foveal depression).
SD-OCT boundaries are expressed on the axial grid of SELFF-OCT (5.6391 um), as for the paper.
Writes csv-files/thickness_<boundary1>-<boundary2>.csv for the total retina and the eight regions.

usage: python thickness.py <dataset data folder> [--workers 4]
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.ndimage import gaussian_filter
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from orthogonal_layer_thickness import physical_grid_thickness

HERE = Path(__file__).resolve().parent
BOUNDARIES = ["ILM", "RNFL-GCL", "IPL-INL", "INL-OPL", "OPL-HFL", "BMEIS", "ISOSJ", "IB_OPR", "OB_RPE"]
PAIRS = [("ILM", "OB_RPE")] + list(zip(BOUNDARIES[:-1], BOUNDARIES[1:]))
# plausibility limits of single ray lengths in axial voxels
LIMITS = {("ILM", "OB_RPE"): (20, 100), ("ILM", "RNFL-GCL"): (0, 20)}
RADIUS_UM = 500.0             # radius of the evaluation region in um (central 1-mm subfield of the ETDRS grid)
AXIAL_SELFF_UM = 5.6391       # axial voxel spacing of SELFF-OCT
SD_TO_SELFF_AXIAL = 0.68657583  # 3.87166976 / 5.6391: SD-OCT axial index -> SELFF-OCT axial grid
EXCLUDED = {"044"}            # no foveal depression


def find_fovea_center(thickness_map, smooth_sigma=1.0, poly_degree=2):
    """(row, col) of the minimum of the smoothed thickness map after removing a fitted polynomial surface."""
    smoothed = gaussian_filter(thickness_map, sigma=smooth_sigma)
    H, W = smoothed.shape
    x, y = np.meshgrid(np.arange(W), np.arange(H))
    X = np.column_stack((x.ravel(), y.ravel()))
    model = make_pipeline(PolynomialFeatures(degree=poly_degree), Ridge(alpha=1.0))
    model.fit(X, smoothed.ravel())
    flattened = smoothed - model.predict(X).reshape(H, W)
    return np.unravel_index(np.argmin(flattened), flattened.shape)


def max_half_square(center, shape):
    """Largest half side of a square around center that fits into a grid of the given shape."""
    center, half = np.array(center), np.array(shape) // 2
    sizes = [min(c - np.clip(c - h, 0, n), np.clip(c + h, 0, n) - c) for c, h, n in zip(center, half, shape)]
    return min(sizes)


def half_square(spacing):
    """Half side h in A-scans of the square [c - h, c + h) whose grid (centered between the A-scans c - 1 and c)
    contains the circle with radius RADIUS_UM: (h - 0.5) * spacing >= RADIUS_UM in both lateral directions."""
    return int(np.ceil(RADIUS_UM / min(spacing[0], spacing[1]) + 0.5))


def spacing_um(nifti_path, axial=None):
    """(B-scan distance, A-scan distance, axial) spacing in um from the NIfTI header (axes x, z, y, in mm),
    rounded to the float32 precision of the header."""
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(nifti_path))
    reader.ReadImageInformation()
    sx, sz, sy = (float(np.float32(s * 1000.0)) for s in reader.GetSpacing())
    return sy, sx, sz if axial is None else float(np.float32(axial))


def load_eye(data, subject, eye):
    """Boundaries (9, rows, cols) in axial voxels and spacing of SELFF-OCT and SD-OCT, both on the SELFF-OCT axial grid."""
    selff = Path(data) / subject / eye / "SELFF-OCT-preproc_v2"
    sd = Path(data) / subject / eye / "SD-OCT"
    b_selff = np.load(selff / "boundaries.npy")
    b_sd = np.load(sd / "boundaries.npy").astype(float) * SD_TO_SELFF_AXIAL
    return (b_selff, spacing_um(selff / "data.nii.gz")), (b_sd, spacing_um(sd / "data.nii.gz", axial=AXIAL_SELFF_UM))


def thickness(boundaries, spacing, i1, i2, limits):
    s_ax = spacing[2]
    mean, _ = physical_grid_thickness(boundaries, i1, i2, spacing, min_thickness=limits[0] * s_ax,
                                      max_thickness=limits[1] * s_ax, sample_step=2, smooth_sigma=10.0,
                                      radius=RADIUS_UM, verbose=0)
    return mean


def run_pair(args):
    data, out, (l1, l2) = args
    i1, i2 = BOUNDARIES.index(l1), BOUNDARIES.index(l2)
    limits = LIMITS.get((l1, l2), (0, 50))
    subjects = sorted(p.name for p in Path(data).iterdir() if p.is_dir() and p.name.isdigit() and p.name not in EXCLUDED)
    rows = []
    for eye in ["OD", "OS"]:
        for subject in subjects:
            (b_selff, sp_selff), (b_sd, sp_sd) = load_eye(data, subject, eye)
            c_selff = find_fovea_center(b_selff[-1] - b_selff[0])
            c_sd = find_fovea_center(b_sd[-1] - b_sd[0])
            h_selff, h_sd = half_square(sp_selff), half_square(sp_sd)
            # Exclusion criterion of the paper ("fovea localization failed or the fovea was located too close to the image
            # boundary"): the evaluation region does not fit into the volume of either device. In this dataset, this covers
            # all excluded eyes except participant 044: their detected centers lie at the border of the SELFF-OCT map, either
            # because the localization failed (038 OD) or because no foveal depression lies inside the field of view. The
            # localization of participant 044 (no foveal depression) fails away from the border, so 044 is excluded explicitly.
            if max_half_square(c_selff, b_selff[0].shape) < h_selff or max_half_square(c_sd, b_sd[0].shape) < h_sd:
                continue
            crop = lambda b, c, h: b[:, c[0] - h:c[0] + h, c[1] - h:c[1] + h]
            rows.append({"subject": subject, "eye": eye,
                         "thickness_SD-OCT": thickness(crop(b_sd, c_sd, h_sd), sp_sd, i1, i2, limits),
                         "thickness_SELFF-OCT": thickness(crop(b_selff, c_selff, h_selff), sp_selff, i1, i2, limits),
                         "fovea_SD-OCT": tuple(int(c) for c in c_sd), "fovea_SELFF-OCT": tuple(int(c) for c in c_selff)})
    csv = out / f"thickness_{l1}-{l2}.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    return csv, len(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", help="data folder of the dataset (contains the participant folders)")
    ap.add_argument("--out", type=Path, default=HERE / "csv-files")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    a.out.mkdir(exist_ok=True)
    with Pool(a.workers) as pool:
        for csv, n in pool.imap_unordered(run_pair, [(a.data, a.out, p) for p in PAIRS]):
            print(f"{csv}: {n} eyes", flush=True)
