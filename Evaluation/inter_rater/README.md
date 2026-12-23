# Inter-rater variability (Technical Validation)

> **For transparency only.** The annotations of the three raters used in this analysis are **not part of the DOCTR dataset and are not released**.
> The code in this folder therefore cannot be run with the published data.
> It is provided to document exactly how the inter-rater values in the paper were computed.

This folder contains the code of the section "Inter-rater variability of retinal layer boundary annotations" of the Technical Validation.
It produced the inter-rater table and the figure "Qualitative example of inter-rater variability (IRV)".

## Study design

Ten SELFF-OCT volumes of seven participants (002 OD, 003 OD, 003 OS, 005 OS, 006 OD, 006 OS, 008 OS, 009 OD, 010 OD, 010 OS) were annotated independently by three raters (R1–R3).
The analysis uses each rater's annotation directly after the manual refinement, before the review by the ophthalmologist.
These intermediate annotations differ from the released `boundaries.npy` files, which contain one annotation per volume that was reviewed by the ophthalmologist and corrected where necessary.
All ten volumes belong to the test set of the segmentation experiment.

## Files

| Script | Content |
|---|---|
| `inter_rater_data.py` | Loading of the rater annotations and nnU-Net predictions, definitions of MAD and IRV (shared by the two scripts below) |
| `compare_raters.py` | MAD rows of the table (R1 ↔ R2, R2 ↔ R3, R1 ↔ R3, R1–R3 ↔ nnU-Net) |
| `plot_irv_figure.py` | IRV row of the table and the IRV figure |

## Definitions

- **MAD** per volume and boundary: mean absolute axial distance between two annotations over all A-scans, in µm (axial voxel spacing 5.6391 µm).
- **IRV** per volume and boundary: standard deviation of the boundary positions of the three raters in each A-scan (`np.std`, ddof = 0), averaged over the A-scans, in µm.
- For both, a margin of 10 voxels at each lateral border is excluded (residual vignetting). "Avg." is the mean over the nine boundaries.
- Table values are mean and standard deviation (ddof = 1) over the ten volumes, written as mean$_{sd}$.
- Figure: the en-face maps show the IRV of each A-scan averaged over the ten volumes (full field, the white boxes mark the evaluated region). The B-scans (volume 010 OD) show the annotation of the rater closest to the median of the three raters, colored by the IRV of each A-scan.

## Internal input format (for reference)

The scripts read the (unreleased) rater annotations from a folder with the layout

```
<rater folder>/<ID>/<EYE>/<RATER>/boundaries.npy    RATER in R1, R2, R3
```

Each file has the shape `(9, 209, 276)` and the same format as `SELFF-OCT-preproc_v2/boundaries.npy` of the dataset.
In addition, `compare_raters.py` reads the post-processed boundaries of the 3D nnU-Net trained on SELFF-OCT (`Segmentation/nnunet/`), and `plot_irv_figure.py` reads the image `010/OD/SELFF-OCT-preproc_v2/data.nii.gz` from the dataset for the B-scan background.
