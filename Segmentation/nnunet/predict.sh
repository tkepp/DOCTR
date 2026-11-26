#!/usr/bin/bash
# Step 3 of the pipeline (see README.md): predict the test volumes of one device with its 3D nnU-Net (fold 0).
# usage: bash predict.sh SD-OCT|SELFF-OCT [output folder, default: predictions/<device>]
set -euo pipefail
cd "$(dirname "$0")"
: "${nnUNet_raw:?}" "${nnUNet_preprocessed:?}" "${nnUNet_results:?}"

case "${1:-}" in
	SD-OCT) ds_id=135; name=DOCTR_SDOCT ;;
	SELFF-OCT) ds_id=130; name=DOCTR_SELFFOCT ;;
	*) echo "usage: $0 SD-OCT|SELFF-OCT [output folder]"; exit 1 ;;
esac
out=${2:-predictions/$1}

nnUNetv2_predict -d $ds_id -c 3d_fullres -f 0 -p nnUNetResEncUNetLPlans -tr nnUNetTrainer_onlyMirror12_500ep \
	-chk checkpoint_final.pth -i "$nnUNet_raw/Dataset${ds_id}_${name}/imagesTs" -o "$out"
