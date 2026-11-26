#!/usr/bin/bash
# Step 2 of the pipeline (see README.md): plan, preprocess and train the 3D nnU-Net of one device (fold 0).
# usage: bash run.sh SD-OCT|SELFF-OCT
# Requires the nnU-Net environment variables nnUNet_raw, nnUNet_preprocessed and nnUNet_results.
set -euo pipefail
cd "$(dirname "$0")"
: "${nnUNet_raw:?}" "${nnUNet_preprocessed:?}" "${nnUNet_results:?}"

case "${1:-}" in
	SD-OCT) ds_id=135 ;;
	SELFF-OCT) ds_id=130 ;;
	*) echo "usage: $0 SD-OCT|SELFF-OCT"; exit 1 ;;
esac

# install the trainer (data augmentation: mirroring along the two lateral axes only, 500 epochs) into nnU-Net
nnunet_dir=$(python -c "import nnunetv2, os; print(os.path.dirname(nnunetv2.__file__))")
cp nnunet_trainer_oct.py "$nnunet_dir/training/nnUNetTrainer/variants/data_augmentation/"

nnUNetv2_plan_and_preprocess -d $ds_id -pl nnUNetPlannerResEncL -c 3d_fullres --verify_dataset_integrity
nnUNetv2_train $ds_id 3d_fullres 0 -p nnUNetResEncUNetLPlans -tr nnUNetTrainer_onlyMirror12_500ep
