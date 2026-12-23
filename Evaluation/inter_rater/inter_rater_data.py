"""Inter-rater annotations of the 10 SELFF-OCT volumes (Technical Validation, "Inter-rater variability of retinal layer
boundary annotations") and the helpers shared by compare_raters.py and plot_irv_figure.py.

The annotations of the three raters R1-R3 are expected in the same layout as the dataset:
    <rater folder>/<ID>/<EYE>/<RATER>/boundaries.npy    e.g. 002/OD/R1/boundaries.npy
with RATER in R1, R2, R3 (rater IDs of the paper). Each file holds the zero-based axial voxel indices of the nine
boundaries on the grid of SELFF-OCT-preproc_v2, shape (9, 209, 276). These are the annotations directly after the manual
refinement, before the review by the ophthalmologist, so they are not identical to the boundaries.npy of the dataset.
The rater annotations are not released; the code documents how the values in the paper were computed.
"""
from pathlib import Path

import numpy as np

# the 10 inter-rater volumes (7 participants), all in the test set of the segmentation experiment
VOLUMES = [("002", "OD"), ("003", "OD"), ("003", "OS"), ("005", "OS"), ("006", "OD"),
           ("006", "OS"), ("008", "OS"), ("009", "OD"), ("010", "OD"), ("010", "OS")]
RATERS = ["R1", "R2", "R3"]
BOUNDARIES = ["ILM", "RNFL-GCL", "IPL-INL", "INL-OPL", "OPL-HFL", "BMEIS", "IS/OSJ", "IB_OPR", "OB_RPE"]
SHAPE = (9, 209, 276)  # (boundary, B-scan, A-scan) of SELFF-OCT-preproc_v2
DZ = 5.6391            # axial voxel spacing of SELFF-OCT [um]
MARGIN = 10            # voxels excluded at each lateral border (residual vignetting)
CROP = (slice(None), slice(MARGIN, -MARGIN), slice(MARGIN, -MARGIN))


def load_rater_annotations(rater_dir):
    """All 30 annotations as {(ID, EYE): array (3, 9, 209, 276)}, raters in the order R1, R2, R3."""
    rater_dir = Path(rater_dir)
    out = {}
    for sub, eye in VOLUMES:
        bnds = []
        for rater in RATERS:
            f = rater_dir / sub / eye / rater / "boundaries.npy"
            b = np.load(f).squeeze().astype(float)
            assert b.shape == SHAPE, (f, b.shape)
            bnds.append(b)
        out[(sub, eye)] = np.stack(bnds)
    return out


def load_nnunet(pred_dir, sub, eye):
    """Post-processed boundaries of the 3D nnU-Net (Segmentation/nnunet/postprocess.py), shape (9, 209, 276)."""
    f = Path(pred_dir) / f"DOCTR_{sub}_{eye}.npy"
    b = np.load(f).squeeze().astype(float)
    assert b.shape == SHAPE and (b >= 0).all(), (f, b.shape)  # the post-processing defines every boundary
    return b


def mad_per_boundary(a, b):
    """Mean absolute axial distance [um] of the nine boundaries, without the lateral margin."""
    return np.abs(a[CROP] - b[CROP]).reshape(9, -1).mean(1) * DZ


def irv_per_boundary(bnds):
    """Inter-rater variability [um] of the nine boundaries: standard deviation of the boundary positions across the
    raters (ddof = 0) in each A-scan, averaged over the A-scans without the lateral margin. bnds: (raters, 9, y, x)."""
    return bnds.std(axis=0)[CROP].reshape(9, -1).mean(1) * DZ


def table_cells(values):
    """'mean_sd' cells (LaTeX) over the volumes: values (volumes, columns), sd with ddof = 1."""
    values = np.asarray(values)
    return " & ".join(f"{m:.2f}$_{{{s:.2f}}}$" for m, s in zip(values.mean(0), values.std(0, ddof=1)))
