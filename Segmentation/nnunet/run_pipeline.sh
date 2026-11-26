#!/usr/bin/bash
# Complete segmentation pipeline of the Technical Validation ("Machine learning-based retinal layer boundary segmentation"), see README.md.
# usage: bash run_pipeline.sh <dataset data folder>
# The nnU-Net folders default to ./nnunet_data; set nnUNet_raw, nnUNet_preprocessed and nnUNet_results to change them.
set -euo pipefail
cd "$(dirname "$0")"
data=${1:?usage: $0 <dataset data folder>}
export nnUNet_raw=${nnUNet_raw:-$PWD/nnunet_data/nnUNet_raw}
export nnUNet_preprocessed=${nnUNet_preprocessed:-$PWD/nnunet_data/nnUNet_preprocessed}
export nnUNet_results=${nnUNet_results:-$PWD/nnunet_data/nnUNet_results}
mkdir -p "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results"

python doctr2nnunet.py "$data"                       # 1. conversion to the nnU-Net format
for device in SD-OCT SELFF-OCT; do
	bash run.sh $device                              # 2. planning, pre-processing, training (fold 0)
	bash predict.sh $device predictions/$device      # 3. prediction of the test volumes
	python postprocess.py predictions/$device        # 4. post-processing, boundary extraction
done
python run_evaluate.py "$data"                       # 5. MAD, DSC, HD95 -> results/
