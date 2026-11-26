"""Step 5 of the pipeline (see README.md): agreement between the post-processed predictions and the manual annotations
of the test volumes (Technical Validation, "Machine learning-based retinal layer boundary segmentation"). Writes results/evaluation_<device>.csv (one row per volume) and prints the mean
and standard deviation over the 20 test volumes of each device.

usage: python run_evaluate.py <dataset data folder> [--predictions predictions] [--device SD-OCT|SELFF-OCT]
"""
import argparse
from pathlib import Path

import pandas as pd

import segmentation_metrics

HERE = Path(__file__).resolve().parent
# nominal voxel spacing in um (x, z, y) used for MAD and HD95
SPACING = {"SD-OCT": (11.7, 3.87, 11.7), "SELFF-OCT": (11.7, 5.6391, 11.7)}
BOUNDARIES = ["ILM", "RNFL-GCL", "IPL-INL", "INL-OPL", "OPL-HFL", "BMEIS", "IS/OSJ", "IB_OPR", "OB_RPE"]
REGIONS = ["RNFL", "GCL+IPL", "INL", "OPL", "ONL", "IS/OS", "OS", "RPE complex"]


def summary(csv):
    ev = pd.read_csv(csv)
    rows = {"MAD (um)": ev["l1_distance [mum]"], "DSC (%)": 100 * ev["dice"], "HD95 (um)": ev["mean_hd95_gc_post [mum]"]}
    rows |= {f"MAD {b} (um)": ev[f"l1_layer_{k} [mum]"] for k, b in enumerate(BOUNDARIES)}
    rows |= {f"DSC {r} (%)": 100 * ev[f"dice_postprocess_class_{k + 1}"] for k, r in enumerate(REGIONS)}
    rows |= {f"HD95 {r} (um)": ev[f"hd95_gc_post_class_{k + 1}"] for k, r in enumerate(REGIONS)}
    return pd.DataFrame({name: [s.mean(), s.std()] for name, s in rows.items()}, index=["mean", "sd"]).T


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", help="data folder of the dataset (contains the participant folders)")
    ap.add_argument("--predictions", type=Path, default=HERE / "predictions",
                    help="folder with one post-processed prediction folder per device")
    ap.add_argument("--device", choices=sorted(SPACING), help="evaluate only this device (default: both)")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    a = ap.parse_args()
    test_subjects = (HERE / "subject_split" / "test_subjects.txt").read_text().split()
    a.out.mkdir(exist_ok=True)
    for device in [a.device] if a.device else SPACING:
        pred = a.predictions / device
        csv = a.out / f"evaluation_{device}.csv"
        segmentation_metrics.get_metrics(path_to_pred_bnd=pred / "boundaries", path_to_pred_seg_post=pred / "fixed_segs",
                                         path_to_data=a.data, test_subs=test_subjects, device=device,
                                         spacing=SPACING[device], output_path=csv)
        print(f"\n{device} ({csv}):\n{summary(csv).round(2).to_string()}\n")
