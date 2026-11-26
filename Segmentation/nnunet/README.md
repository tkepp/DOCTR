# 3D nnU-Net segmentation (Technical Validation)

Code of the section "Machine learning-based retinal layer boundary segmentation" of the Technical Validation.

One 3D nnU-Net ([nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet), residual encoder plans `nnUNetPlannerResEncL`, configuration `3d_fullres`, fold 0) is trained per device on the manual annotations of 36 participants and applied to the 20 test volumes of the other 10 participants. The participants are listed in `subject_split/train_subjects.txt` and `subject_split/test_subjects.txt` (identical to `test_subjects.txt` of the dataset). nnU-Net splits the 72 training volumes into five folds. Fold 0 is used, i.e., the model is trained on about 80 % of the training volumes, and the remaining 20 % are used by nnU-Net to monitor the training.

## Setup

```bash
pip install -r ../../requirements.txt   # Python >= 3.10
```

## Pipeline

`run_pipeline.sh <data folder>` runs all steps for both devices. `<data folder>` is the `data/` folder of the dataset download, which contains one folder per participant. The nnU-Net folders default to `./nnunet_data/`. Set `nnUNet_raw`, `nnUNet_preprocessed` and `nnUNet_results` to place them elsewhere.

| Step | Script | Output |
|---|---|---|
| 1. Conversion to the nnU-Net format | `doctr2nnunet.py <data folder>` | `$nnUNet_raw/Dataset135_DOCTR_SDOCT` (folder `SD-OCT`), `$nnUNet_raw/Dataset130_DOCTR_SELFFOCT` (folder `SELFF-OCT-preproc_v2`) |
| 2. Planning, pre-processing, training | `run.sh SD-OCT\|SELFF-OCT` | model in `$nnUNet_results` |
| 3. Prediction of the test volumes | `predict.sh SD-OCT\|SELFF-OCT` | `predictions/<device>/DOCTR_<ID>_<eye>.nii.gz` |
| 4. Post-processing, boundary extraction | `postprocess.py predictions/<device>` | `predictions/<device>/fixed_segs/`, `predictions/<device>/boundaries/` |
| 5. MAD, DSC, HD95 | `run_evaluate.py <data folder>` | `results/evaluation_<device>.csv`, mean and SD printed |

The trainer `nnUNetTrainer_onlyMirror12_500ep` (`nnunet_trainer_oct.py`) trains for 500 epochs and restricts the data augmentation to mirroring along the two lateral axes. `run.sh` copies it into the installed nnU-Net package.

The metrics are defined in `segmentation_metrics.py` and in the paper (Technical Validation, "Evaluation metrics"). They are computed on the post-processed masks and boundaries. For SELFF-OCT, 10 voxels at each lateral border are excluded. MAD and HD95 use the nominal voxel spacing (11.7, 3.87, 11.7) µm for SD-OCT and (11.7, 5.6391, 11.7) µm for SELFF-OCT.

`plot_3d_nnunet_view.py` draws the qualitative example of the paper (manual annotation vs. prediction, participant 010 OS).
