"""Step 2 of the thickness agreement: r, bias and LoA per region (table of the thickness agreement in the paper).

Per region: Pearson r, Bland-Altman bias and limits of agreement (LoA) for multiple observations per individual
(Bland & Altman 2007; both eyes of most participants), 95% CIs from a cluster bootstrap over participants
(10,000 resamples, percentile intervals), and the mean thicknesses. Difference = SD-OCT - SELFF-OCT.
Writes csv-files/agreement_stats.csv.

usage: python agreement_stats.py [--thickness csv-files]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ba_stats import ba_rm

HERE = Path(__file__).resolve().parent
REGIONS = {"RNFL": "ILM-RNFL-GCL", "GCL+IPL": "RNFL-GCL-IPL-INL", "INL": "IPL-INL-INL-OPL", "OPL": "INL-OPL-OPL-HFL",
           "ONL": "OPL-HFL-BMEIS", "IS/OS": "BMEIS-ISOSJ", "OS": "ISOSJ-IB_OPR", "RPE complex": "IB_OPR-OB_RPE",
           "Total retina": "ILM-OB_RPE"}
N_BOOT = 10000


def stats(sd, selff, subj):
    """r, bias, lower LoA, upper LoA (multiple observations per individual)."""
    d = sd - selff
    _, _, _, (lo, hi) = ba_rm(d, subj)
    return [np.corrcoef(selff, sd)[0, 1], d.mean(), lo, hi]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--thickness", type=Path, default=HERE / "csv-files", help="output folder of thickness.py")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    rows = []
    for region in ["Total retina"] + [r for r in REGIONS if r != "Total retina"]:
        df = pd.read_csv(a.thickness / f"thickness_{REGIONS[region]}.csv", dtype={"subject": str})
        sd, selff, subj = df["thickness_SD-OCT"].values, df["thickness_SELFF-OCT"].values, df.subject.values
        est = stats(sd, selff, subj)
        # cluster bootstrap: resampled participants get new ids, so that duplicates are separate clusters
        ids = np.unique(subj)
        idx = {s: np.where(subj == s)[0] for s in ids}
        boot = []
        for _ in range(N_BOOT):
            pick = rng.choice(ids, len(ids))
            ii = np.concatenate([idx[s] for s in pick])
            cl = np.concatenate([[j] * len(idx[s]) for j, s in enumerate(pick)])
            boot.append(stats(sd[ii], selff[ii], cl))
        ci = np.percentile(np.array(boot), [2.5, 97.5], axis=0)
        row = {"region": region, "n_eyes": len(df), "n_participants": len(ids)}
        for k, name in enumerate(["r", "bias", "loa_lower", "loa_upper"]):
            row |= {name: est[k], f"{name}_ci_lo": ci[0, k], f"{name}_ci_hi": ci[1, k]}
        row |= {"d": ((sd + selff) / 2).mean(), "d_SD-OCT": sd.mean(), "d_SELFF-OCT": selff.mean()}
        rows.append(row)
        print(f"{region:13s} n={len(df)} eyes/{len(ids)} participants  r={est[0]:.2f} [{ci[0, 0]:.2f}, {ci[1, 0]:.2f}]  "
              f"bias={est[1]:.1f} [{ci[0, 1]:.1f}, {ci[1, 1]:.1f}]  LoA {est[2]:.1f} [{ci[0, 2]:.1f}, {ci[1, 2]:.1f}] .. "
              f"{est[3]:.1f} [{ci[0, 3]:.1f}, {ci[1, 3]:.1f}]  d={row['d']:.2f} SD={sd.mean():.2f} SELFF={selff.mean():.2f}")
    out = a.thickness / "agreement_stats.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("written", out)
