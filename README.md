# A dual-device optical coherence tomography dataset for 3D retinal layer boundary segmentation (DOCTR)

Code for the data descriptor of the DOCTR dataset: pre-processing, label masks and Technical Validation.

- **Dataset:** Harvard Dataverse, https://doi.org/10.7910/DVN/BY5SVE
- **Data descriptor:** see the dataset page on Harvard Dataverse (https://doi.org/10.7910/DVN/BY5SVE) for the reference
- **Code license:** MIT (`LICENSE`)

Retinal OCT volumes of both eyes of 46 participants, acquired with a Spectralis SD-OCT and a SELFF-OCT device, with annotations of nine retinal layer boundaries.

## Description

Optical coherence tomography (OCT) is an important imaging modality in ophthalmology for diagnosing and monitoring retinal diseases, but its use is typically restricted to clinical settings. Recent advances in compact and portable OCT technologies are transitioning OCT into a patient-operated tool for more frequent disease monitoring. This dataset comprises paired volumetric OCT scans of both eyes of 46 healthy participants, acquired in the same session with a clinically established spectral-domain OCT (SD-OCT) system (Spectralis, Heidelberg Engineering) and a compact self-examination low-cost full-field OCT (SELFF-OCT) demonstrator (visotec GmbH). This results in 184 OCT volumes. Manual annotations of nine retinal layer boundaries are provided for every volume as boundary arrays and label masks, together with age, sex and eye laterality. SELFF-OCT volumes are provided in two pre-processing stages. The data are described in detail in the associated data descriptor.

## Dataset

### Access

The dataset can be downloaded from the dataset page (https://doi.org/10.7910/DVN/BY5SVE) after entering name, institution and email address and accepting the data use agreement (DUA). The DUA permits the use of the data for research and statistical analysis.

### Contents

```
DOCTR/
├── README.md
├── DUA_DOCTR.pdf                   data use agreement
├── meta_data.csv                   age and sex per participant
├── test_subjects.txt               participant numbers of the test set
├── code/                           this code (pre-processing and technical validation)
└── data/
    └── <ID>/                       participant number, e.g. 002
        └── <EYE>/                  OD (right eye) or OS (left eye)
            ├── SD-OCT/
            ├── SELFF-OCT-preproc_v1/
            └── SELFF-OCT-preproc_v2/
                ├── data.nii.gz         image volume (spacing in mm)
                ├── boundaries.npy      axial positions of the 9 layer boundaries
                └── layer_masks.nii.gz  label mask on the grid of data.nii.gz
```

Each of the three image folders of an eye contains the same three files.

| Folder | Description |
| --- | --- |
| `SD-OCT` | Spectralis volumes at their original resolution |
| `SELFF-OCT-preproc_v1` | SELFF-OCT volumes after the first pre-processing stage (vignetting correction, logarithmic scaling and percentile clipping) |
| `SELFF-OCT-preproc_v2` | `SELFF-OCT-preproc_v1` after the second pre-processing stage (smoothing, gamma correction and lateral resampling to 11.7 µm, the lateral spacing of the Spectralis scans), stored as 8-bit |

The SELFF-OCT annotations were made on `SELFF-OCT-preproc_v2` and transferred to the `SELFF-OCT-preproc_v1` grid.

`meta_data.csv` has one row per participant with the columns `ID` (participant number, identical to the folder name), `sex` (`f`: female, `m`: male) and `age` (age at the time of acquisition in years).

### Data format

#### Coordinate system and orientation

- `x` and `y` denote the lateral directions and `z` the axial direction.
- In all NIfTI files, the axes are stored in the order `(x, z, y)`. `data.nii.gz` and `layer_masks.nii.gz` of the same folder have identical array sizes.
- The NIfTI header contains the voxel spacing in millimeters and the origin `(0, 0, 0)`. The direction matrix is the identity.
- The axial index increases from the vitreous toward the choroid.

#### Array sizes, voxel spacings and data types (per eye)

| Folder | NIfTI shape `(Nx, Nz, Ny)` | Voxel spacing in µm `(sx, sz, sy)` | Data type of `data.nii.gz` | Shape of `boundaries.npy` `(9, Ny, Nx)` |
| --- | --- | --- | --- | --- |
| `SD-OCT` | (512, 496, 512) | (11.7\*, 3.87, 11.7\*) | uint8 | (9, 512, 512) |
| `SELFF-OCT-preproc_v1` | (1280, 200, 720) | (2.5, 5.6, 3.4) | float32 | (9, 720, 1280) |
| `SELFF-OCT-preproc_v2` | (276, 200, 209) | (11.7, 5.6, 11.7) | uint8 | (9, 209, 276) |

\*Median value, since the lateral voxel spacing of the SD-OCT volumes varies slightly between eyes (11.1 to 13.3 µm). The exact spacing is stored in the header of each `data.nii.gz`.

All `layer_masks.nii.gz` files are stored as uint8.

`SELFF-OCT-preproc_v1` keeps the original SELFF-OCT voxel spacing. In `SELFF-OCT-preproc_v2`, both lateral axes were resampled to 11.7 µm, whereas the axial spacing was not changed.

#### Layer boundaries (`boundaries.npy`)

The array has the shape `(9, Ny, Nx)`. Each entry is the zero-based axial voxel index of a boundary at one lateral position `(x, y)`. Along the first axis, the boundaries are ordered from the inner to the outer retina:

| Index | Abbreviation | Boundary |
| --- | --- | --- |
| 0 | ILM | Internal limiting membrane |
| 1 | RNFL-GCL | Retinal nerve fiber layer / ganglion cell layer |
| 2 | IPL-INL | Inner plexiform layer / inner nuclear layer |
| 3 | INL-OPL | Inner nuclear layer / outer plexiform layer |
| 4 | OPL-HFL | Outer plexiform layer / Henle fiber layer |
| 5 | BMEIS | Boundary of myoid and ellipsoid of inner segments |
| 6 | IS/OSJ | Inner/outer segment junction |
| 7 | IB_OPR | Inner boundary of the outer photoreceptor region |
| 8 | OB_RPE | Outer boundary of the retinal pigment epithelium |

All nine boundaries are defined at every lateral position. The files contain no missing values or placeholders for invalid or uncertain positions.

#### Label masks (`layer_masks.nii.gz`)

| Label | Region                    |
| ----- | ------------------------- |
| 0     | Vitreous                  |
| 1     | RNFL                      |
| 2     | GCL + IPL                 |
| 3     | INL                       |
| 4     | OPL                       |
| 5     | ONL                       |
| 6     | IS/OS                     |
| 7     | OS                        |
| 8     | RPE complex               |
| 9     | Choroid and deeper tissue |

The masks are derived from the boundaries with `oct_utils/boundaries2masks.py` (`code/oct_utils/boundaries2masks.py` in the dataset). Labels 1 to 8 are the regions between consecutive boundaries. A region starts at the voxel of its upper boundary, i.e., a voxel at the axial index of boundary `k` belongs to the region below boundary `k`.

#### Usage notes

- The SD-OCT and SELFF-OCT volumes are paired by participant and eye only. No spatial registration between the two devices is provided.
- `SELFF-OCT-preproc_v1` retains the original lateral sampling, in which retinal vessels remain visible, whereas `SELFF-OCT-preproc_v2` is suited for layer segmentation.
- Due to residual vignetting, the annotations at the lateral borders of the SELFF-OCT volumes are less reliable. Annotations within 117 µm of the lateral borders can be excluded from quantitative analyses, as in the technical validation of the data descriptor.
- Each eye is represented by a single SELFF-OCT volume acquired without motion correction. Quantitative analyses of single volumes should take acquisition-related variability into account.
- Analyses that depend on the IB_OPR, such as the thicknesses of the outer segment region and the RPE complex, should take into account that this boundary may retain a systematic offset from the automatic pre-segmentation of the annotation software.

#### Reading the data

```python
import numpy as np
import SimpleITK as sitk

folder = "data/002/OD/SD-OCT"
img = sitk.ReadImage(f"{folder}/data.nii.gz")
print(img.GetSize(), img.GetSpacing())                         # (Nx, Nz, Ny), spacing in mm
vol = sitk.GetArrayFromImage(img)                              # numpy array of shape (Ny, Nz, Nx)
mask = sitk.GetArrayFromImage(sitk.ReadImage(f"{folder}/layer_masks.nii.gz"))  # (Ny, Nz, Nx)
bnd = np.load(f"{folder}/boundaries.npy")                      # (9, Ny, Nx)
ilm_depth_mm = bnd[0] * img.GetSpacing()[1]                    # ILM depth at each lateral position
```

Note that nibabel (`nib.load(...).get_fdata()`) returns the array in the stored order `(Nx, Nz, Ny)`.

## Repository contents

| Folder | Content |
| --- | --- |
| `Preprocessing/` | `preprocess_stage2.py`: second SELFF-OCT pre-processing stage. Documentation of the processing of the original device files (see below): `convert_spectralis_vol2nifti.py`, `preprocess_selffoct_stage1.py`, `quality_control_model.py`, `xml2nifti.py` |
| `oct_utils/` | `upsample_boundaries.py`, `boundaries2masks.py`: transfer of the annotations to the first stage and label masks |
| `Evaluation/inter_rater/` | Technical Validation: inter-rater variability of retinal layer boundary annotations |
| `Evaluation/thickness_agreement/` | Technical Validation: cross-device consistency of retinal thickness measurements |
| `Evaluation/fellow_eye_correlation/` | Supplementary analysis: correlation of the retinal thickness between fellow eyes |
| `Segmentation/nnunet/` | Technical Validation: machine learning-based retinal layer boundary segmentation |

The same code is available in the folder `code/` of the dataset on Harvard Dataverse and in the GitHub repository https://github.com/tkepp/DOCTR. The GitHub repository is provided in addition, for questions and issues regarding the dataset and the code. The code for converting the original device files, for the first pre-processing stage and for the quality assessment of the SELFF-OCT volumes is included to document these steps and their parameters. It operates on the original files of the devices, which are not part of the dataset, and therefore cannot be run on the published data.

In the dataset, all paths below are relative to the folder `code/`.

### Requirements

```bash
pip install -r requirements.txt   # Python >= 3.10
```

In all commands below, `<DOCTR_DIR>` is the `data` folder of the dataset download.

## Pre-processing and label masks

```bash
# SELFF-OCT-preproc_v1/data.nii.gz -> SELFF-OCT-preproc_v2/data.nii.gz
python Preprocessing/preprocess_stage2.py <DOCTR_DIR> --directory_out <OUTPUT_DIR>
# SELFF-OCT-preproc_v2/boundaries.npy -> SELFF-OCT-preproc_v1/boundaries.npy and layer_masks.nii.gz
python oct_utils/upsample_boundaries.py <DOCTR_DIR> --output_dir <OUTPUT_DIR>
# boundaries.npy -> layer_masks.nii.gz in every folder below <DIR>
python oct_utils/boundaries2masks.py <DIR>
```

## Processing of the original device files (documentation)

These scripts show how the published files were created from the original files of the devices. These files are not part of the dataset.

```bash
# Spectralis .vol -> SD-OCT/data.nii.gz
python Preprocessing/convert_spectralis_vol2nifti.py LR --raw_dir <RAW_DATA_DIR> --subjects_file <SUBJECTS_FILE> --out_dir <OUTPUT_DIR>
# quality classes of all SELFF-OCT volumes and selection of one candidate volume per acquisition series
# (the trained model weights are not included for data protection reasons)
python Preprocessing/quality_control_model.py <RAW_DATA_DIR>
# reconstructed SELFF-OCT volume (.ac.rec) -> SELFF-OCT-preproc_v1/data.nii.gz
python Preprocessing/preprocess_selffoct_stage1.py --raw_dir <RAW_DATA_DIR> --volume_list <VOLUME_LIST> --out_dir <OUTPUT_DIR>
# boundary annotation of the annotation software (Iowa Reference Algorithms, XML) -> boundaries.npy and layer_masks.nii.gz
python Preprocessing/xml2nifti.py <Surfaces XML> <data.nii.gz> --out <OUTPUT_DIR>
```

The reconstruction of the SELFF-OCT volumes (`.ac.rec`) from the raw data of the device was performed with the proprietary reconstruction software of the device and is not included.
`quality_control_model.py` classifies each SELFF-OCT volume and keeps, per acquisition series, the volume of the class "clean" with the highest quality value of the reconstruction software. A human rater then selected one of the three candidates per eye. Further options and the expected input layout are described at the top of each script.

`preprocess_stage2.py` and `upsample_boundaries.py` write to `<OUTPUT_DIR>` and leave `<DOCTR_DIR>` unchanged. Without `--output_dir`, `upsample_boundaries.py` writes into `<DOCTR_DIR>` and overwrites the published `SELFF-OCT-preproc_v1` labels. `boundaries2masks.py` always writes next to the boundaries, so `python oct_utils/boundaries2masks.py <DOCTR_DIR>` overwrites the published masks. Run it on a copy to keep them. Run any script with `--help` for all options.

## Technical Validation

### Inter-rater variability of retinal layer boundary annotations

The annotations of the three raters for the ten inter-rater SELFF-OCT volumes are not part of the dataset and are not released.
The code in `Evaluation/inter_rater/` is provided for transparency only, to document how the inter-rater values in the paper were computed. It cannot be run with the published data.
Definitions of MAD and IRV are described in `Evaluation/inter_rater/README.md`.

### Cross-device consistency of retinal thickness measurements

```bash
cd Evaluation/thickness_agreement
python thickness.py <DOCTR_DIR>     # thicknesses per eye and region -> csv-files/thickness_<boundary1>-<boundary2>.csv
python agreement_stats.py           # r, bias, LoA (multiple observations per individual), bootstrap CIs -> csv-files/agreement_stats.csv
python plot_bland_altman.py         # scatter and Bland-Altman plot of the total retina -> figures/BlandAltman_total_retina.{eps,pdf}
python trend_analysis.py            # t-test of the slope of SELFF-OCT on SD-OCT against 1 (proportional bias) and supplementary statistics -> csv-files/trend_analysis.csv
```

The thickness is measured perpendicular to the layers in the central 1-mm subfield around the automatically detected fovea center. Eyes whose evaluation region does not fit into the volume of either device and participant 044 (no foveal depression) are excluded, leaving 84 eyes of 44 participants.

The fellow-eye correlations of the thickness (supplementary analysis, not reported in the paper) are computed in `Evaluation/fellow_eye_correlation/` from the csv files of `thickness.py`, which are not shipped with the code and are computed from the dataset first.

```bash
cd Evaluation/fellow_eye_correlation
python ../thickness_agreement/thickness.py <DOCTR_DIR>         # -> ../thickness_agreement/csv-files/thickness_<boundary1>-<boundary2>.csv
python fellow_eye_correlation.py ../thickness_agreement/csv-files   # Pearson r between OD and OS -> fellow_eye_correlation.csv
```

### Machine learning-based retinal layer boundary segmentation

One 3D nnU-Net per device is trained on the manual annotations of 36 participants and applied to the 20 test volumes of the other 10 participants (`test_subjects.txt` of the dataset).

```bash
cd Segmentation/nnunet
bash run_pipeline.sh <DOCTR_DIR>
```

`run_pipeline.sh` runs conversion, training, prediction, post-processing and evaluation for both devices. The steps, the nnU-Net configuration and the evaluation are described in `Segmentation/nnunet/README.md`.

## Citation

If you use the DOCTR dataset or this code, please cite the data descriptor. Its reference is given on the dataset page on Harvard Dataverse (https://doi.org/10.7910/DVN/BY5SVE).

## License

The code is licensed under the MIT license (`LICENSE`). The use of the data is governed by the DOCTR data use agreement on the dataset page.
