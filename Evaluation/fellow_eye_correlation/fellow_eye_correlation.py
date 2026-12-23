"""Fellow-eye correlations of the retinal thickness (supplementary analysis, not reported in the paper).

For the participants with both eyes in the thickness agreement analysis, the Pearson correlation between the right (OD)
and the left eye (OS) is computed for
  * the SD-OCT thickness,
  * the SELFF-OCT thickness,
  * the device difference (SD-OCT minus SELFF-OCT, as in the Bland-Altman analysis).

Input: the csv files written by Evaluation/thickness_agreement/thickness.py, one file per region
(thickness_<boundary1>-<boundary2>.csv) with the columns subject, eye, thickness_SD-OCT and thickness_SELFF-OCT.
They are not shipped with the code and are computed from the dataset first. Regions without a csv file are skipped,
so thickness_ILM-OB_RPE.csv alone gives the correlations of the total retina.

usage (from this folder, <DOCTR_DIR> is the data folder of the dataset that contains the participant folders):
  python ../thickness_agreement/thickness.py <DOCTR_DIR>     # -> ../thickness_agreement/csv-files/thickness_*.csv
  python fellow_eye_correlation.py ../thickness_agreement/csv-files
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REGIONS = {"Total retina": "ILM-OB_RPE", "RNFL": "ILM-RNFL-GCL", "GCL+IPL": "RNFL-GCL-IPL-INL",
           "INL": "IPL-INL-INL-OPL", "OPL": "INL-OPL-OPL-HFL", "ONL": "OPL-HFL-BMEIS", "IS/OS": "BMEIS-ISOSJ",
           "OS": "ISOSJ-IB_OPR", "RPE complex": "IB_OPR-OB_RPE"}


def fellow_eye_r(df):
    """Pearson r between OD and OS for SD-OCT, SELFF-OCT and their difference, and the number of participants."""
    df = df.assign(difference=df["thickness_SD-OCT"] - df["thickness_SELFF-OCT"])
    wide = df.pivot(index="subject", columns="eye", values=["thickness_SD-OCT", "thickness_SELFF-OCT", "difference"])
    wide = wide.dropna()  # participants with both eyes
    r = {q: np.corrcoef(wide[(q, "OD")], wide[(q, "OS")])[0, 1]
         for q in ["thickness_SD-OCT", "thickness_SELFF-OCT", "difference"]}
    return len(wide), r


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("thickness", type=Path, help="output folder of thickness.py (csv-files)")
    ap.add_argument("--out", type=Path, default=Path("fellow_eye_correlation.csv"))
    a = ap.parse_args()
    rows = []
    for region, pair in REGIONS.items():
        csv = a.thickness / f"thickness_{pair}.csv"
        if not csv.exists():  # region not computed
            continue
        df = pd.read_csv(csv, dtype={"subject": str})
        n, r = fellow_eye_r(df)
        rows.append({"region": region, "n_participants_both_eyes": n, "r_SD-OCT": r["thickness_SD-OCT"],
                     "r_SELFF-OCT": r["thickness_SELFF-OCT"], "r_difference": r["difference"]})
    res = pd.DataFrame(rows)
    print("Pearson r between fellow eyes (OD vs OS), participants with both eyes:")
    print(res.round(2).to_string(index=False))
    res.to_csv(a.out, index=False)
    print("written", a.out)
