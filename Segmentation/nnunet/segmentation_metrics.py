"""Agreement between the post-processed 3D nnU-Net predictions and the manual annotations (Technical Validation).

Per volume:
  MAD   mean absolute axial distance of the nine boundaries, overall and per boundary [um]
  DSC   Dice similarity coefficient of the post-processed mask, averaged over the eight retinal regions
  HD95  95th percentile Hausdorff distance of the post-processed mask per retinal region [um]
For SELFF-OCT, 10 voxels at each lateral border are excluded.
"""
import os

import numpy as np
import pandas as pd
import SimpleITK as sitk
from grand_challenge_metrics.stats import percentile_hausdorff_distance


def l1_distance(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))


def l1_distance_per_layer(y_true, y_pred):
    n_layers = y_true.shape[0]
    return np.abs(y_true - y_pred).reshape(n_layers, -1).mean(axis=-1)


def calculate_dice_score(y_true, y_pred, exclude_classes=None, smooth=1e-6):
    """Dice score per class and its mean over all classes present in y_true or y_pred, except exclude_classes."""
    if exclude_classes is None:
        exclude_classes = []
    all_classes = np.unique(np.concatenate([y_true.flatten(), y_pred.flatten()]))
    included_classes = [cls for cls in all_classes if cls not in exclude_classes]
    if len(included_classes) == 0:
        return {'mean_dice': 0.0, 'class_dice': {}}
    class_dice_scores = {}
    for class_id in included_classes:
        true_mask = (y_true == class_id)
        pred_mask = (y_pred == class_id)
        intersection = np.sum(true_mask & pred_mask)
        class_dice_scores[class_id] = (2.0 * intersection + smooth) / (np.sum(true_mask) + np.sum(pred_mask) + smooth)
    return {'mean_dice': np.mean(list(class_dice_scores.values())), 'class_dice': class_dice_scores}


def calculate_metrics(gt_seg, pred_seg_post, gt_arr, pred_arr, subject, eye, spacing):
    """Metrics of one volume. gt_seg/pred_seg_post: label masks (y, z, x), gt_arr/pred_arr: boundaries (9, y, x),
    spacing: voxel spacing in um, (x, z, y) as in the NIfTI files."""
    row = {"subject": f"{int(subject):03d}", "eye": eye}
    # regions 1-8: exclude the vitreous (0) and the tissue below OB_RPE (highest label)
    exclude_classes = [0, np.max(gt_seg)]

    dice = calculate_dice_score(gt_seg, pred_seg_post, exclude_classes=exclude_classes, smooth=1e-6)
    row["dice"] = dice['mean_dice']

    row['l1_distance [mum]'] = l1_distance(gt_arr, pred_arr) * spacing[1]
    l1_layers = l1_distance_per_layer(gt_arr, pred_arr) * spacing[1]

    hd95 = {}
    for class_id in np.unique(gt_seg)[1:-1]:
        hd95[f'class_{class_id}'] = percentile_hausdorff_distance(
            gt_seg == class_id,
            pred_seg_post == class_id,
            percentile=0.95,
            voxelspacing=spacing,
        )
    row["mean_hd95_gc_post [mum]"] = np.mean(list(hd95.values()))
    for class_id, class_hd95 in hd95.items():
        row[f"hd95_gc_post_{class_id}"] = class_hd95

    for layer_idx, l1_layer in enumerate(l1_layers):
        row[f"l1_layer_{layer_idx} [mum]"] = l1_layer
    for class_id, class_dice in dice['class_dice'].items():
        row[f"dice_postprocess_class_{class_id}"] = class_dice
    return row


FOLDER = {"SD-OCT": "SD-OCT", "SELFF-OCT": "SELFF-OCT-preproc_v2"}  # image folder of each device in the dataset


def get_metrics(path_to_pred_bnd, path_to_pred_seg_post, path_to_data, test_subs, device, spacing, output_path):
    """Evaluate both eyes of each test subject and write one row per volume to output_path (CSV).

    path_to_pred_bnd:      predicted boundaries, DOCTR_<sub>_<eye>.npy
    path_to_pred_seg_post: post-processed predicted masks, DOCTR_<sub>_<eye>.nii.gz
    path_to_data:          data folder of the dataset (<sub>/<eye>/<folder>/layer_masks.nii.gz and boundaries.npy)
    device:                "SD-OCT" or "SELFF-OCT"
    """
    df_result = []
    for subject in test_subs:
        subject = int(subject)
        for eye in ["OD", "OS"]:
            name = f"DOCTR_{subject:03d}_{eye}"
            pred_arr = np.load(os.path.join(path_to_pred_bnd, f"{name}.npy")).squeeze()
            pred_seg_post = sitk.GetArrayFromImage(
                sitk.ReadImage(os.path.join(path_to_pred_seg_post, f"{name}.nii.gz"))).astype(np.uint8)
            gt_dir = os.path.join(path_to_data, f"{subject:03d}", eye, FOLDER[device])
            gt_seg = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(gt_dir, "layer_masks.nii.gz"))).astype(np.uint8)
            gt_arr = np.load(os.path.join(gt_dir, "boundaries.npy")).squeeze()

            # SELFF-OCT: exclude 10 voxels at each lateral border (residual vignetting)
            if device == "SELFF-OCT":
                gt_arr = gt_arr[:, 10:-10, 10:-10]
                pred_arr = pred_arr[:, 10:-10, 10:-10]
                gt_seg = gt_seg[10:-10, :, 10:-10]
                pred_seg_post = pred_seg_post[10:-10, :, 10:-10]

            row = calculate_metrics(gt_seg=gt_seg, pred_seg_post=pred_seg_post, gt_arr=gt_arr, pred_arr=pred_arr,
                                    subject=subject, eye=eye, spacing=spacing)
            print(f"{name}: DSC {row['dice']:.4f}, MAD {row['l1_distance [mum]']:.4f} um, "
                  f"HD95 {row['mean_hd95_gc_post [mum]']:.4f} um")
            df_result.append(row)
    pd.DataFrame(df_result).to_csv(output_path, index=False)
