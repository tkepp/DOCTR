"""IRV row of the inter-rater table and the figure "Qualitative example of inter-rater variability (IRV)"
(Technical Validation, "Inter-rater variability of retinal layer boundary annotations").

IRV: standard deviation of the boundary positions of the three raters (ddof = 0) in each A-scan, averaged per volume and
boundary over the A-scans without a margin of 10 voxels at each lateral border; 'Avg.' is the mean over the nine
boundaries. The table gives mean_sd over the 10 volumes (sd with ddof = 1).
Figure: top row, three B-scans of volume 010 OD (B-scans 41, 104 and 164) with the rater annotation closest to the median
of the three raters, colored by the IRV of each A-scan; below, en-face maps of the IRV of each boundary, averaged over the
10 volumes (full field). White boxes and lines mark the evaluated region.
Writes results/irv_per_volume.csv, results/irv_latex_row.txt and figures/inter_rater_variability.{png,pdf,eps}.

usage: python plot_irv_figure.py <rater folder> <dataset data folder>
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
from matplotlib import colors
from matplotlib.collections import LineCollection

from inter_rater_data import BOUNDARIES, DZ, MARGIN, irv_per_boundary, load_rater_annotations, table_cells

HERE = Path(__file__).resolve().parent
EXAMPLE = ("010", "OD")  # volume of the B-scans
CROP_TOP = 50            # axial voxels removed at the top of the B-scans
FRAME_LW, MARGIN_LW, DASH_LW = 1.5, 1.0, 1.0  # line widths [pt]: B-scan frames, evaluated region, B-scan positions


def colored_line(ax, line, irv_um, cmap, vmin, vmax, lw):
    """Boundary `line` (axial position per A-scan), each segment colored by the IRV of its A-scan."""
    x = np.arange(len(line))
    pts = np.array([x, line]).T.reshape(-1, 1, 2)
    lc = LineCollection(np.concatenate([pts[:-1], pts[1:]], axis=1), cmap=mpl.colormaps[cmap],
                        norm=colors.Normalize(vmin=vmin, vmax=vmax))
    lc.set_array(np.asarray(irv_um)[:-1])
    lc.set_linewidth(lw)
    ax.add_collection(lc)


def closest_to_median(bnds):
    """Annotation of the rater closest (L2) to the median of all raters. bnds: (raters, 9, y, x)."""
    median = np.median(bnds, axis=0)
    return bnds[np.argmin([np.linalg.norm(b - median) for b in bnds])]


def margin_box(ax, ny, nx, full_height=False):
    """Evaluated region: margin of MARGIN voxels at each lateral border (pixel edges at +-0.5). In the B-scans only the
    A-scan direction is cropped, so two vertical lines are drawn."""
    x0, x1 = MARGIN - 0.5, nx - MARGIN - 0.5
    if full_height:
        for x in (x0, x1):
            ax.axvline(x, color="white", linewidth=MARGIN_LW, zorder=5)
        return
    y0, y1 = MARGIN - 0.5, ny - MARGIN - 0.5
    ax.add_patch(mpl.patches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="white",
                                       linewidth=MARGIN_LW, zorder=5))


def plot(raters, image, out_stem, cmap="jet", dpi=300):
    n_bscans = image.shape[0]
    bidx = [n_bscans // 5, n_bscans // 2, n_bscans // 5 * 4]
    cs = ["#EE7733", "#4477AA", "#228833"]
    fs_title, fs_cbar, headwidth, headlength = 6, 6, 4, 6
    vmin, vmax = 0.5 * DZ, 2. * DZ

    bnds = raters[EXAMPLE]
    line = closest_to_median(bnds) - CROP_TOP
    irv_line = bnds.std(axis=0) * DZ

    fig = plt.figure(figsize=(6.8, 7.4), dpi=dpi)
    gs = gridspec.GridSpec(4, 3, height_ratios=[3, 4, 4, 4], hspace=0.1, wspace=0.05)
    for i in range(3):
        ax = fig.add_subplot(gs[0, i])
        bscan = image[bidx[i]][CROP_TOP:]
        ax.matshow(bscan, cmap="gray", vmax=bscan.max() * 1.1)
        for b in range(9):
            colored_line(ax, line[b, bidx[i]], irv_line[b, bidx[i]], cmap, vmin, vmax, lw=0.6)
        margin_box(ax, *bscan.shape, full_height=True)
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(cs[i]); spine.set_linewidth(FRAME_LW)

    irv_maps = np.mean([v.std(axis=0) * DZ for v in raters.values()], axis=0)  # (9, y, x), mean over the volumes
    for b in range(9):
        ax = fig.add_subplot(gs[b // 3 + 1, b % 3])
        ax.imshow(irv_maps[b], cmap=cmap, vmin=vmin, vmax=vmax)
        margin_box(ax, *irv_maps[b].shape)
        for y in bidx:
            ax.axhline(y=y, color="white", linestyle="--", linewidth=DASH_LW, dashes=(4, 16))
        ax.set_title(BOUNDARIES[b], fontsize=fs_title)
        if b in [2, 5, 8]:
            nx = irv_maps.shape[-1]
            for y, c in zip(bidx, cs):
                ax.annotate("", xy=(nx - 1, y), xytext=(nx + 4, y), arrowprops=dict(
                    facecolor=c, shrink=0.05, width=1, headwidth=headwidth, headlength=headlength, linewidth=0.))
        ax.set_xticks([]); ax.set_yticks([])

    cbar_ax = fig.add_axes([0.25, 0.09, 0.5, 0.015])
    cbar = plt.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(vmin=vmin, vmax=vmax), cmap=cmap),
                        cax=cbar_ax, orientation="horizontal")
    cbar.ax.tick_params(labelsize=fs_cbar)
    cbar.set_label("Standard Deviation (µm)", fontsize=fs_cbar)
    for ext in ["png", "pdf", "eps"]:
        fig.savefig(f"{out_stem}.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rater_dir", type=Path, help="folder with <ID>/<EYE>/<R1|R2|R3>/boundaries.npy")
    ap.add_argument("data_dir", type=Path, help="data folder of the dataset (image of the example B-scans)")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    ap.add_argument("--figures", type=Path, default=HERE / "figures")
    a = ap.parse_args()

    raters = load_rater_annotations(a.rater_dir)
    per_volume = pd.DataFrame([irv_per_boundary(b) for b in raters.values()], columns=BOUNDARIES,
                              index=[f"{s} {e}" for s, e in raters])
    per_volume.insert(0, "Avg.", per_volume.mean(1))
    row = f"IRV & {table_cells(per_volume.values)} \\\\"
    a.out.mkdir(parents=True, exist_ok=True)
    per_volume.to_csv(a.out / "irv_per_volume.csv")
    (a.out / "irv_latex_row.txt").write_text(row + "\n")
    print(row)

    sub, eye = EXAMPLE
    image = sitk.GetArrayFromImage(sitk.ReadImage(str(a.data_dir / sub / eye / "SELFF-OCT-preproc_v2" / "data.nii.gz")))
    a.figures.mkdir(parents=True, exist_ok=True)
    plot(raters, image, a.figures / "inter_rater_variability")
    print("written", a.out, a.figures)
