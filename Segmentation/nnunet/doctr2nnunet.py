"""Convert the DOCTR dataset into the nnU-Net raw format (step 1 of the pipeline, see README.md).

One nnU-Net dataset per device:
  SD-OCT    -> Dataset135_DOCTR_SDOCT    (folder SD-OCT)
  SELFF-OCT -> Dataset130_DOCTR_SELFFOCT (folder SELFF-OCT-preproc_v2, second pre-processing stage)
Training cases: the 36 participants in subject_split/train_subjects.txt (both eyes),
test cases (imagesTs): the 10 participants in subject_split/test_subjects.txt (= test_subjects.txt of the dataset).
nnU-Net splits the training cases into its own five folds, of which fold 0 is used.

usage: python doctr2nnunet.py <dataset data folder> [--out $nnUNet_raw]
"""
import argparse
import json
import os
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASETS = {"SD-OCT": (135, "DOCTR_SDOCT", "SD-OCT"),
            "SELFF-OCT": (130, "DOCTR_SELFFOCT", "SELFF-OCT-preproc_v2")}  # device: (dataset id, name, image folder)
LABELS = {"background": 0, "RNFL": 1, "GCL+IPL": 2, "INL": 3, "OPL": 4, "ONL": 5,
          "IS/OS": 6, "OS": 7, "RPE complex": 8, "Choroid and deeper tissue": 9}  # = label table of the dataset README


def read_subjects(name):
    return [s.strip() for s in (HERE / "subject_split" / name).read_text().split() if s.strip()]


def convert(data, out, device):
    ds_id, name, folder = DATASETS[device]
    dataset_dir = Path(out) / f"Dataset{ds_id}_{name}"
    train = read_subjects("train_subjects.txt")
    test = read_subjects("test_subjects.txt")
    for split, subjects, with_labels in [("Tr", train, True), ("Ts", test, False)]:
        (dataset_dir / f"images{split}").mkdir(parents=True, exist_ok=True)
        if with_labels:
            (dataset_dir / f"labels{split}").mkdir(parents=True, exist_ok=True)
        for subject in subjects:
            for eye in ["OD", "OS"]:
                src = Path(data) / subject / eye / folder
                case_id = f"DOCTR_{subject}_{eye}"
                shutil.copy2(src / "data.nii.gz", dataset_dir / f"images{split}" / f"{case_id}_0000.nii.gz")
                if with_labels:
                    shutil.copy2(src / "layer_masks.nii.gz", dataset_dir / f"labels{split}" / f"{case_id}.nii.gz")
    dataset_json = {"channel_names": {"0": "OCT"}, "labels": LABELS, "numTraining": 2 * len(train),
                    "file_ending": ".nii.gz", "description": f"DOCTR {folder}"}
    with open(dataset_dir / "dataset.json", "w") as f:
        json.dump(dataset_json, f, indent=2)
    print(f"{dataset_dir}: {2 * len(train)} training cases, {2 * len(test)} test cases")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", help="data folder of the dataset (contains the participant folders)")
    ap.add_argument("--out", default=os.environ.get("nnUNet_raw"), help="nnU-Net raw folder (default: $nnUNet_raw)")
    ap.add_argument("--device", choices=sorted(DATASETS), help="convert only this device (default: both)")
    a = ap.parse_args()
    assert a.out, "set --out or the environment variable nnUNet_raw"
    for device in [a.device] if a.device else DATASETS:
        convert(a.data, a.out, device)
