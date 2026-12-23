"""MAD rows of the inter-rater table (Technical Validation, "Inter-rater variability of retinal layer boundary
annotations"): mean absolute distance (MAD) between the annotations of each pair of raters and between each rater and the
3D nnU-Net trained on SELFF-OCT, for the 10 inter-rater volumes.

Per volume and boundary, the MAD is the mean absolute axial distance over all A-scans without a margin of 10 voxels at
each lateral border; 'Avg.' is the mean over the nine boundaries. The table gives mean_sd over the 10 volumes (sd with
ddof = 1). The nnU-Net predictions are the post-processed boundaries of the segmentation pipeline
(Segmentation/nnunet, steps 1-4 of run_pipeline.sh); all 10 volumes belong to its test set.
Writes results/mad_per_volume.csv, results/mad_summary.csv and results/mad_latex_rows.txt.

usage: python compare_raters.py <rater folder> [--nnunet ../../Segmentation/nnunet/predictions/SELFF-OCT/boundaries]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from inter_rater_data import BOUNDARIES, RATERS, VOLUMES, load_nnunet, load_rater_annotations, mad_per_boundary, \
    table_cells

HERE = Path(__file__).resolve().parent
PAIRS = [("R1", "R2"), ("R2", "R3"), ("R1", "R3"), ("R1", "nnU-Net"), ("R2", "nnU-Net"), ("R3", "nnU-Net")]  # paper order

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rater_dir", type=Path, help="folder with <ID>/<EYE>/<R1|R2|R3>/boundaries.npy")
    ap.add_argument("--nnunet", type=Path, default=HERE.parents[1] / "Segmentation/nnunet/predictions/SELFF-OCT/boundaries",
                    help="post-processed nnU-Net boundaries DOCTR_<ID>_<EYE>.npy")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    a = ap.parse_args()

    raters = load_rater_annotations(a.rater_dir)
    rows = []
    for sub, eye in VOLUMES:
        b = dict(zip(RATERS, raters[(sub, eye)]))
        b["nnU-Net"] = load_nnunet(a.nnunet, sub, eye)
        for x, y in PAIRS:
            m = mad_per_boundary(b[x], b[y])
            rows.append({"subject": sub, "eye": eye, "pair": f"{x} <-> {y}", "Avg.": m.mean(), **dict(zip(BOUNDARIES, m))})
    df = pd.DataFrame(rows)

    cols = ["Avg."] + BOUNDARIES
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "mad_per_volume.csv", index=False)
    summary = df.groupby("pair", sort=False)[cols].agg(["mean", "std"])
    summary.to_csv(a.out / "mad_summary.csv")
    lines = [f"{pair} & {table_cells(g[cols].values)} \\\\" for pair, g in df.groupby("pair", sort=False)]
    (a.out / "mad_latex_rows.txt").write_text("\n".join(lines) + "\n")
    pd.set_option("display.width", 250)
    print(summary.xs("mean", axis=1, level=1).round(2).to_string())
    print("\n" + "\n".join(lines))
    print("written", a.out)
