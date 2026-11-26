"""Qualitative example of the Technical Validation: manual annotation vs. 3D nnU-Net prediction for participant 010 OS (SELFF-OCT left, SD-OCT right),
with xz- and yz-cross-sections and an en-face view.

SD-OCT B-scans are cropped axially by 248/58 voxels (top/bottom); SELFF-OCT B-scans show the same axial extent in um,
cropped from the top only. All B-scan panels have the height BSCAN_H x column width.

usage: python plot_3d_nnunet_view.py <dataset data folder> [--predictions predictions] -> figures/3axes_010_OS_3dnnunet.*
(predictions: output folder of predict.sh + postprocess.py, see README.md)
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import SimpleITK as sitk
from PIL import Image

HERE = Path(__file__).resolve().parent

subject, eye = "010", "OS"

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("data", type=Path, help="data folder of the dataset (contains the participant folders)")
ap.add_argument("--predictions", type=Path, default=HERE / "predictions")
args = ap.parse_args()
EYE_DIR = args.data / subject / eye
PRED = args.predictions
OUT = HERE / "figures"

# B-scan panel height relative to the column width (= SD-OCT B-scans of the original figure: 2500*131/90/6150)
BSCAN_H = 0.592

# --- colours (same as original figure, "MSS") ---
colors = np.array([
    (0.0, 0.0, 0.0), (0.0, 0.45, 0.70), (0.90, 0.62, 0.0), (0.0, 0.60, 0.50),
    (0.80, 0.47, 0.65), (0.95, 0.90, 0.25), (0.35, 0.70, 0.90), (0.90, 0.16, 0.16),
    (0.0, 0.45, 0.70), (0.90, 0.62, 0.0),
])
default_palette = (colors.flatten() * 255).astype(int).tolist()
default_palette += [0] * (256 * 3 - len(default_palette))
palette_lines = [tuple(c) for c in colors[1:]]  # skip black (label 0)


def blend(img, labels, alpha, palette):
    """Gray-scale en-face image `img` with the label map `labels` (2D, labels 0-255) blended on top with the given
    alpha. The palette (list of RGB triplets) maps labels to colors. Pixels with an RGB value of exactly white in the
    colorized label map are left unchanged."""
    x = np.array(img, dtype=float)
    x = (x - x.min()) / (x.max() - x.min()) * 255
    x = np.repeat(x[:, :, np.newaxis], 3, axis=-1)
    lab = Image.fromarray(labels.astype(np.uint8)).convert("P")
    lab.putpalette(palette)
    lab = np.array(lab.convert("RGB")).astype(np.int64)
    is_white = np.repeat((lab == 255).all(axis=2)[:, :, np.newaxis], 3, axis=-1)
    a = np.where(is_white, 0.0, alpha).astype(np.float32)
    out = (1.0 - a) * x + a * np.where(is_white, 0, lab)
    out = (out - out.min()) / (out.max() - out.min())
    return (out * 255).astype(np.uint8)


def enface_boundary(coords, depth):
    """Label map (num_z, num_x) of all boundaries crossing axial index `depth`; NaN coords are skipped."""
    lab = np.zeros(coords.shape[1:])
    for b in range(coords.shape[0]):
        lab[np.round(coords[b]) == depth] = b + 1
    return lab


def load_img(path):
    im = sitk.ReadImage(str(path))
    return sitk.GetArrayFromImage(im), tuple(s * 1000 for s in im.GetSpacing())  # array (y, z, x); spacing (x, z, y) in um


def load_bnd(path):
    c = np.load(path).astype(float)
    c[c < 0] = np.nan  # missing boundary -> not drawn
    return c


img_selff, sp_selff = load_img(EYE_DIR / "SELFF-OCT-preproc_v2" / "data.nii.gz")
img_spect, sp_spect = load_img(EYE_DIR / "SD-OCT" / "data.nii.gz")
datasets = [
    dict(device="SELFF-OCT", img=img_selff, spacing=sp_selff,
         gt=load_bnd(EYE_DIR / "SELFF-OCT-preproc_v2" / "boundaries.npy"),
         pred=load_bnd(PRED / "SELFF-OCT" / "boundaries" / f"DOCTR_{subject}_{eye}.npy"),
         axi=139, bid=104, crop_lat=5, crop_ax=None),  # crop_ax set below (same axial extent as SD-OCT)
    dict(device="SD-OCT", img=img_spect, spacing=sp_spect,
         gt=load_bnd(EYE_DIR / "SD-OCT" / "boundaries.npy"),
         pred=load_bnd(PRED / "SD-OCT" / "boundaries" / f"DOCTR_{subject}_{eye}.npy"),
         axi=316, bid=253, crop_lat=0, crop_ax=(248, 58)),  # axi 316 = 217 on the 5.6391 um grid
]

# same axial extent (um) for SELFF-OCT as for the cropped SD-OCT window, cropped from the top only
_sd = datasets[1]
sd_extent_um = (_sd["img"].shape[1] - sum(_sd["crop_ax"])) * _sd["spacing"][1]
n_selff = int(round(sd_extent_um / datasets[0]["spacing"][1]))
datasets[0]["crop_ax"] = (datasets[0]["img"].shape[1] - n_selff, 0)
print(f"axial extent: SD-OCT {sd_extent_um:.1f} um, SELFF-OCT {n_selff * datasets[0]['spacing'][1]:.1f} um "
      f"(top crop {datasets[0]['crop_ax'][0]} px)")

lw, alpha, lw_view = 0.4, 0.5, 0.5
fontSize_title = 7
num_boundaries = 9
ncols = 2
titles = ["Manual annotation", "3D nnU-Net"]

processed = []
for d in datasets:
    s = slice(d["crop_lat"], -d["crop_lat"]) if d["crop_lat"] else slice(None)
    top, bottom = d["crop_ax"]
    blends = [blend(d["img"][s, d["axi"], s], enface_boundary(c[:, s, s], d["axi"]),
                                  alpha=alpha, palette=default_palette) for c in (d["gt"], d["pred"])]
    img = d["img"][s, top:d["img"].shape[1] - bottom, s]
    preds = [c[:, s, s] - top for c in (d["gt"], d["pred"])]
    d = dict(d, axi=d["axi"] - top)
    num_bscans, num_depth, num_x = img.shape
    lat_x, ax_z, lat_y = d["spacing"]
    processed.append(dict(d, img=img, preds=preds, blends=blends, x_mid=num_x // 2,
                          num_bscans=num_bscans, num_depth=num_depth, num_x=num_x,
                          # panel height / panel width (all panels of a device have the same width)
                          bscan_h=BSCAN_H,
                          enface_h=num_bscans * lat_y / (num_x * lat_x)))

# --- layout: devices side by side (full page width), 2 columns x 3 rows per device ---
# Row heights are the larger of the two devices; the smaller panel is vertically centered in its row.
page_width = 7.0  # inches, full text width
heights = {d["device"]: [d["bscan_h"]] * 2 + [d["enface_h"]] for d in processed}
row_h = [max(h[r] for h in heights.values()) for r in range(3)]

col_w = page_width / 4.25  # 4 columns + gaps
fig = plt.figure(figsize=(page_width, sum(row_h) * col_w * 1.07 + 0.35), dpi=300)
gs = fig.add_gridspec(3, 5, height_ratios=row_h, width_ratios=[1, 1, 0.08, 1, 1],
                      hspace=0.03, wspace=0.03, left=0.03, right=0.99, top=0.90, bottom=0.01)
ax = np.empty((2, 3, ncols), dtype=object)  # device, row, column
for d_idx, d in enumerate(processed):
    for r in range(3):
        for c in range(ncols):
            a = fig.add_subplot(gs[r, c + 3 * d_idx])
            pos = a.get_position()
            h = pos.height * heights[d["device"]][r] / row_h[r]
            a.set_position([pos.x0, pos.y0 + (pos.height - h) / 2, pos.width, h])
            ax[d_idx, r, c] = a

dash = dict(color="w", linestyle="--", dashes=(5, 10), linewidth=lw_view)
for d_idx, d in enumerate(processed):
    A = ax[d_idx]
    img, axi, bid, x_mid = d["img"], d["axi"], d["bid"], d["x_mid"]
    for a, c in zip(A[0], d["preds"]):  # xz: B-scan
        a.imshow(img[bid], cmap="gray", aspect="auto", interpolation="antialiased")
        for k in range(num_boundaries):
            a.plot(c[k, bid], color=palette_lines[k % 5], linewidth=lw)
        a.axhline(axi, **dash); a.axvline(x_mid, **dash)
    cross = img[:, :, x_mid].T
    for a, c in zip(A[1], d["preds"]):  # yz: orthogonal cross-section
        a.imshow(cross, cmap="gray", aspect="auto", interpolation="antialiased")
        for k in range(num_boundaries):
            a.plot(np.arange(d["num_bscans"]), c[k, :, x_mid], color=palette_lines[k % 5], linewidth=lw)
        a.axhline(axi, **dash); a.axvline(bid, **dash)
    for a, blend in zip(A[2], d["blends"]):  # xy: en face
        a.imshow(blend, aspect="auto")
        a.axhline(bid, **dash); a.axvline(x_mid, **dash)
    for a in A[:2].flatten():
        a.set_ylim(d["num_depth"] - 0.5, -0.5)
    for r, lab in enumerate(["$xz$", "$yz$", "$xy$"]):
        A[r, 0].set_ylabel(lab, fontsize=fontSize_title - 1, labelpad=2)

for a in ax.flatten():
    a.set_xticks([]); a.set_yticks([])

# headers at a common height for both devices
y_top = max(ax[i, 0, 0].get_position().y1 for i in range(2))
for d_idx, d in enumerate(processed):
    l, r = ax[d_idx, 0, 0].get_position(), ax[d_idx, 0, 1].get_position()
    for p_, t in zip((l, r), titles):
        fig.text((p_.x0 + p_.x1) / 2, y_top + 0.01, t, ha="center", va="bottom", fontsize=fontSize_title)
    fig.text((l.x0 + r.x1) / 2, y_top + 0.06, d["device"], ha="center", va="bottom",
             fontsize=fontSize_title + 1, fontweight="bold")

OUT.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf", "eps", "svg"):
    fig.savefig(OUT / f"3axes_{subject}_{eye}_3dnnunet.{ext}", dpi=300, bbox_inches="tight")
print("panel h/w:", {k: np.round(v, 3).tolist() for k, v in heights.items()})
print("saved to", OUT)
