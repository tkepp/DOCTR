#!/usr/bin/env python

"""
preprocess_stage2.py: Second SELFF-OCT pre-processing stage (smoothing, gamma
correction, lateral resampling). Turns SELFF-OCT-preproc_v1 into SELFF-OCT-preproc_v2.

Works directly on the published DOCTR folder layout:
    <input_dir>/<SUBJECT>/<EYE>/SELFF-OCT-preproc_v1/data.nii.gz    (read)
    <output_dir>/<SUBJECT>/<EYE>/SELFF-OCT-preproc_v2/data.nii.gz   (written)

Usage:
    python preprocess_stage2.py <DOCTR_DIR> --directory_out <OUTPUT_DIR>
"""

__author__      = "Marc Steffen Seibel"

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
import tqdm
import os
from scipy.ndimage import gaussian_filter1d
from scipy import ndimage
import SimpleITK as sitk
from typing import Tuple, Dict, List, Optional, Union, Any
import multiprocessing as mp
from functools import partial


def sitk_resample(sitk_arr: sitk.Image, new_spacing: Tuple[float, float, float], method: str = 'linear') -> sitk.Image:
    """
    Resample a SimpleITK image to a new spacing.
    
    Args:
        sitk_arr: Input SimpleITK image
        new_spacing: Target spacing as (x, y, z) tuple in micrometers
        method: Interpolation method - 'linear', 'nearest', or 'bspline3'
        
    Returns:
        Resampled SimpleITK image
        
    Reference:
        https://discourse.itk.org/t/resampling-difference-between-simpleitk-and-scipys-zoom/4548
    """
    if method == 'linear':
        interpolation_method = sitk.sitkLinear
    elif method == 'nearest':
        interpolation_method = sitk.sitkNearestNeighbor
    elif method == 'bspline3':
        interpolation_method = sitk.sitkBSpline3
    else:
        raise ValueError('Invalid method')
    print(sitk_arr.GetSize(), sitk_arr.GetSpacing())
    new_shape = [int(np.round(sitk_arr.GetSize()[i] * sitk_arr.GetSpacing()[i] / new_spacing[i])) for i in range(3)]
    print(new_shape)
    resampled_arr = sitk.Resample(sitk_arr,
                                  new_shape,
                                  sitk.Transform(),
                                  interpolation_method,
                                  sitk_arr.GetOrigin(),
                                  new_spacing,
                                  sitk_arr.GetDirection(),
                                  0.0,
                                  sitk_arr.GetPixelIDValue()
                                 )
    return resampled_arr


def copy_metadata(source: sitk.Image, target: sitk.Image) -> sitk.Image:
    """
    Copy all metadata from source image to target image.
    
    Args:
        source: Source SimpleITK image with metadata
        target: Target SimpleITK image to receive metadata
        
    Returns:
        Target image with copied metadata
    """
    for key in source.GetMetaDataKeys():
        value = source.GetMetaData(key)
        target.SetMetaData(key, value)
    return target

def smooth_gaussian(data: np.ndarray, average_scans: Union[int, np.ndarray], axis: Union[int, List[int]] = 0) -> np.ndarray:
    """
    Apply Gaussian smoothing along specified axes.
    
    Args:
        data: Input volume array
        average_scans: Number of scans to include in smoothing (must be odd). Can be array for multiple axes.
        axis: Axis or list of axes along which to apply smoothing
        
    Returns:
        Smoothed volume array
    """
    if (average_scans > 1).any():
        assert (average_scans % 2 == 1).all(), 'average_scans must be odd'
        truncate = 4.
        radius = (average_scans - 1) // 2
        sigma = radius / truncate
        
        print('Filter settings:\n Sigma: ', sigma, '\nRadius: ', radius, '\nAxis: ', axis)
        # combine 1d gaussian filters to 2d gaussian filter
        if type(axis) == int:
            data = gaussian_filter1d(data, sigma=sigma, axis=axis, radius=radius)
        elif hasattr(axis, '__iter__'):
            for i in range(len(axis)):
                if sigma[i] == 0:
                    continue
                data = gaussian_filter1d(data, sigma=sigma[i], axis=axis[i], radius=radius[i])
    return data


def _normalize01(x: np.ndarray, vmin: Optional[float], vmax: Optional[float]) -> np.ndarray:
    if vmin is None:
        vmin = x.min()
    if vmax is None:
        vmax = x.max()
    return (x - vmin) / (vmax - vmin + 1e-9)

def _plot(img_slice: np.ndarray, dpi: int) -> Tuple[plt.Figure, plt.Axes]:
    """
    Create a matplotlib figure for an image slice without padding.
    
    Args:
        img_slice: 2D image array to plot
        dpi: Dots per inch for the figure
        
    Returns:
        Tuple of (figure, axes)
    """
    width_px, height_px = img_slice.shape[1], img_slice.shape[0]
    figsize = (width_px / dpi, height_px / dpi)
    fig, ax = plt.subplots(1, 1, figsize=figsize, dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.matshow(img_slice, cmap='gray')
    ax.set_xticks([])
    ax.set_yticks([])
    return fig, ax

def _plot_3axis(data: np.ndarray, z_middle: int, x_middle: int, y_middle: int, title: Optional[str] = None) -> None:
    """
    Create and save plots along all three axes with guiding lines.
    
    Args:
        data: 3D volume array
        z_middle: Index for z-axis slice
        x_middle: Index for x-axis slice
        y_middle: Index for y-axis slice
        title: Optional filename prefix for saving plots
    """
    dpi = 100
    img_slice = data[z_middle]
    fig, ax = _plot(img_slice, dpi)
    ax.axhline(y=x_middle, color='r', linestyle='--')
    if title is not None:
        plt.savefig(title + '_z_middle_w_guiding.png', dpi=dpi, bbox_inches=None, pad_inches=0)

    fig, ax = _plot(data[:,x_middle], dpi)
    ax.axhline(y=z_middle, color='r', linestyle='--')
    ax.axvline(x=y_middle, color='r', linestyle='--')
    if title is not None:
        plt.savefig(title + '_x_middle_w_guiding.png', dpi=dpi, bbox_inches=None, pad_inches=0)

    fig, ax = _plot(data[:, :, y_middle].T, dpi)
    if title is not None:
        plt.savefig(title + '_y_middle.png', dpi=dpi, bbox_inches=None, pad_inches=0)

def savesitk(arr: np.ndarray, spacing: Tuple[float, float, float], fname_out: str) -> None:
    """
    Save numpy array as NIfTI file with spacing information.
    
    Args:
        arr: Volume array to save
        spacing: Voxel spacing as (x, y, z) tuple
        fname_out: Output filename path
    """
    data = sitk.GetImageFromArray(arr)
    data.SetSpacing(spacing)
    sitk.WriteImage(data, fileName=fname_out)

def process(fname: str, 
            target_spacing: Tuple[float, float, float], 
            resampling_method: str = 'linear', 
            show_figures: bool = False, 
            smoothing: Optional[str] = None,
            figure_dir: Optional[str] = None,
            name: str = '') -> sitk.Image:
    """
    Process a single SELFF-OCT volume file with vignetting correction, smoothing, and resampling.
    
    Args:
        fname: Path to a SELFF-OCT-preproc_v1 data.nii.gz
        target_spacing: Target voxel spacing as (lateral, axial, lateral) in micrometers
        resampling_method: Interpolation method ('linear', 'nearest', 'bspline3')
        show_figures: Whether to generate and save diagnostic figures
        smoothing: Smoothing method ('manual_labelling', 'isotropic_gaussian', 'isotropic_boxcar')
        figure_dir: Directory for the diagnostic figures (only used if show_figures)
        name: Prefix for the figure file names, e.g. '002_OD'
        
    Returns:
        Processed SimpleITK image
    """
    assert smoothing is not None, 'Smoothing method must be specified'
    print('File: ', fname)
    
    sitk_data = sitk.ReadImage(fname)
    data = sitk.GetArrayFromImage(sitk_data)
    sitk_home_oct_spacing = (2.5215, 5.6391, 3.39128) 
    
    x_middle = 110
    z_middle,  y_middle = data.shape[0]//2,  data.shape[2]//2

    if smoothing == 'manual_labelling':
        kernel = np.ones((25,1,5))
        kernel /= kernel.sum()
        data = ndimage.convolve(data, kernel, mode='constant')
    elif smoothing == 'isotropic_gaussian':
        data = smooth_gaussian(data, average_scans=np.array([9,1,9]), axis=[0,2])
    elif smoothing == 'isotropic_boxcar':
        kernel = np.ones((7,1,7))
        kernel /= kernel.sum()
        data = ndimage.convolve(data, kernel, mode='constant')
    if show_figures:
        min_dr, max_dr = data.min(), data.max()
        _plot_3axis(data, z_middle, x_middle, y_middle, title=f'{figure_dir}/{name}_4_smoothed')
        savesitk((data.astype(np.float32) - min_dr) / (max_dr - min_dr), sitk_home_oct_spacing, f'{figure_dir}/{name}_4_smoothed.nii.gz')
        
    data = _normalize01(data, None, None)
    data = data**1.25

    sitk_arr = sitk.GetImageFromArray(data) # sitk flips axis 0 and 2

    if show_figures:
        min_dr, max_dr = data.min(), data.max()
        _plot_3axis(data, z_middle, x_middle, y_middle, title=f'{figure_dir}/{name}_5_gamma')
        savesitk((data.astype(np.float32) - min_dr) / (max_dr - min_dr), sitk_home_oct_spacing, f'{figure_dir}/{name}_5_gamma.nii.gz')
    
    sitk_arr.SetSpacing(sitk_home_oct_spacing)
    sitk_arr.SetMetaData('device','SELFF-OCT_v6')
    sitk_arr_resampled = sitk_resample(sitk_arr, target_spacing, method=resampling_method)

    arr = sitk.GetArrayFromImage(sitk_arr_resampled)
    # Resampling might increase the values beyond [0, 1] so we have to normalize the data again. (should not be a problem for linear resampling.)
    arr = _normalize01(arr, arr.min(), arr.max())
    arr = np.round(arr * 255).astype(np.uint8)
    
    if show_figures:
        z_middle, y_middle = arr.shape[0]//2, arr.shape[2]//2
        _plot_3axis(arr, z_middle, x_middle, y_middle, title=f'{figure_dir}/{name}_6_resampled')
        savesitk(arr, np.array(target_spacing) / 1000, f'{figure_dir}/{name}_6_resampled.nii.gz')

    sitk_arr_resampled = sitk.GetImageFromArray(arr)
    sitk_arr_resampled = copy_metadata(sitk_arr, sitk_arr_resampled)
    sitk_arr_resampled.SetSpacing(np.array(target_spacing) / 1000)

    print('Spacing: ', sitk_arr_resampled.GetSpacing())
    return sitk_arr_resampled


def rescale_surface_data(src_directory, dst_directory, target_spacing, original_spacing):
    surfaces = np.load(src_directory / 'boundaries.npy')
    surfaces = surfaces * original_spacing[1] / target_spacing[1]
    np.save(dst_directory / 'boundaries.npy', surfaces)
    return surfaces

def surfaces2segmentation(surface_data_lines, num_bscans, num_enface_scans, num_ascans):
    """Converts surface data coordinates to segmentation in a 3D volume."""
    layer_seg_np = np.zeros((num_bscans, num_enface_scans, num_ascans)).astype(np.uint8)
    z = np.arange(num_enface_scans)
    for s in range(surface_data_lines.shape[0]): # segmentation classes
        surface = np.round(surface_data_lines[s]).astype(np.uint32)
        layer_seg_np[(z[None, :, None] >= surface[:, None, :])] = s + 1
    return layer_seg_np


def process_single_file(row: Dict[str, str],
                        input_dir: str,
                        base_dir_out: str,
                        target_spacing: Tuple[float, float, float],
                        resampling_method: str,
                        show_figures: bool,
                        smoothing: str) -> Dict[str, Any]:
    """
    Process one eye - wrapper function for multiprocessing.

    Args:
        row: Dictionary with sub_id, eye and fname (path to the SELFF-OCT-preproc_v1 data.nii.gz)
        input_dir: Root of the DOCTR dataset
        base_dir_out: Output root
        target_spacing: Target voxel spacing in micrometers
        resampling_method: Interpolation method
        show_figures: Whether to generate diagnostic figures
        smoothing: Smoothing method to apply

    Returns:
        Dictionary with sub_id, eye, error flag and error message
    """
    sub_id, eye, fname = row['sub_id'], row['eye'], row['fname']
    try:
        sitk_arr_resampled = process(
            fname,
            target_spacing=target_spacing,
            resampling_method=resampling_method,
            show_figures=show_figures,
            smoothing=smoothing,
            figure_dir=os.path.join(base_dir_out, 'figures', 'preprocessing'),
            name=f'{sub_id}_{eye}')

        print(f'Writing file from subject {sub_id} {eye}...')
        directory = Path(base_dir_out) / sub_id / eye / 'SELFF-OCT-preproc_v2'
        os.makedirs(directory, exist_ok=True)
        sitk.WriteImage(sitk_arr_resampled, str(directory / 'data.nii.gz'))

        # Only for an axial spacing other than the published one: rescale the published
        # SELFF-OCT-preproc_v2 boundaries axially and write matching masks. The lateral
        # target spacing has to stay at the published 11.7 um for this to be valid.
        original_spacing = (11.7, 5.6391, 11.7)
        if target_spacing[1] != original_spacing[1]:
            assert target_spacing[0] == original_spacing[0] and target_spacing[2] == original_spacing[2], \
                'Boundaries can only be rescaled axially; keep the lateral spacing at 11.7 um.'
            src_directory_annotations_sub = Path(input_dir) / sub_id / eye / 'SELFF-OCT-preproc_v2'
            surface_data_lines = rescale_surface_data(src_directory_annotations_sub, directory, target_spacing, original_spacing)
            num_ascans, num_enface_scans, num_bscans = sitk_arr_resampled.GetSize()
            segmentation = surfaces2segmentation(surface_data_lines, num_bscans, num_enface_scans, num_ascans)
            segmentation = sitk.GetImageFromArray(segmentation)
            segmentation.CopyInformation(sitk_arr_resampled)
            sitk.WriteImage(segmentation, str(directory / 'layer_masks.nii.gz'))
        return {'sub_id': sub_id, 'eye': eye, 'error': False, 'message': None}

    except Exception as e:
        print('Error processing file: ', fname, '\nError message: ', str(e))
        return {'sub_id': sub_id, 'eye': eye, 'error': True, 'message': str(e)}

def main(
         input_dir: str,
         base_dir_out: str,
         target_spacing: Tuple[float, float, float] = (11.7, 5.6391, 11.7),
         resampling_method: str = 'linear',
         show_figures: bool = False,
         num_processes: Optional[int] = None,
         smoothing: Optional[str] = None,
         subjects=None
         ) -> None:
    """
    Main processing pipeline for batch processing SELFF-OCT volumes.

    Args:
        input_dir: Root of the DOCTR dataset (contains the subject folders)
        base_dir_out: Output root; results go to <SUBJECT>/<EYE>/SELFF-OCT-preproc_v2/
        target_spacing: Target voxel spacing (lateral, axial, lateral) in micrometers
        resampling_method: Interpolation method for resampling
        show_figures: Whether to generate diagnostic figures
        num_processes: Number of parallel processes (defaults to min(8, num_files))
        smoothing: Smoothing method to apply
        subjects: Optional list of subject IDs to process (if None, process all subjects in the dataset)
    """
    if subjects is None:
        subjects = [s for s in os.listdir(input_dir) if s.isdigit()]
    meta = []
    for sub_id in sorted(subjects):
        for eye in ['OD', 'OS']:
            fname = os.path.join(input_dir, sub_id, eye, 'SELFF-OCT-preproc_v1', 'data.nii.gz')
            if os.path.isfile(fname):
                meta.append({'sub_id': sub_id, 'eye': eye, 'fname': fname})
    if not meta:
        raise FileNotFoundError(f'No <SUBJECT>/<EYE>/SELFF-OCT-preproc_v1/data.nii.gz found in {input_dir}')
    print(f"Found {len(meta)} files to process.")

    if show_figures:
        os.makedirs(os.path.join(base_dir_out, 'figures', 'preprocessing'), exist_ok=True)

    if num_processes is None:
        num_processes = min(8, len(meta))
    num_processes = max(1, min(num_processes, len(meta), mp.cpu_count()))

    process_func = partial(
        process_single_file,
        input_dir=input_dir,
        base_dir_out=base_dir_out,
        target_spacing=target_spacing,
        resampling_method=resampling_method,
        show_figures=show_figures,
        smoothing=smoothing,
    )

    with mp.Pool(processes=num_processes) as pool:
        results = list(tqdm.tqdm(
            pool.imap(process_func, meta),
            total=len(meta),
            desc="Processing files"
        ))

    results = pd.DataFrame(results)
    results.to_csv(os.path.join(base_dir_out, 'processing_results.csv'), index=False)
    print(f"Processing complete: {(~results['error']).sum()} of {len(results)} volumes written. "
          f"Results saved to {base_dir_out}/processing_results.csv")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Turn SELFF-OCT-preproc_v1 into SELFF-OCT-preproc_v2.")
    parser.add_argument("input_dir", type=str, help="Root of the DOCTR dataset (contains the subject folders)")
    parser.add_argument("--directory_out", type=str, required=True, help="Output root")
    parser.add_argument("--target_spacing", type=float, nargs=3, default=(11.7, 5.6391, 11.7))
    parser.add_argument("--resampling_method", type=str, default='linear', choices=['linear', 'nearest', 'bspline3'])
    parser.add_argument("--smoothing", type=str, default='manual_labelling',
                        choices=['manual_labelling', 'isotropic_gaussian', 'isotropic_boxcar'])
    parser.add_argument("--num_processes", type=int, default=8)
    parser.add_argument("--show_figures", action="store_true")
    parser.add_argument("--subjects", nargs="+", help="Optional list of subject IDs to process, e.g. 002 003")
    args = parser.parse_args()

    os.makedirs(args.directory_out, exist_ok=True)
    with open(os.path.join(args.directory_out, 'args.txt'), 'w') as f:
        f.write(str(args))

    main(base_dir_out=args.directory_out,
         input_dir=args.input_dir,
         target_spacing=tuple(args.target_spacing),
         resampling_method=args.resampling_method,
         show_figures=args.show_figures,
         smoothing=args.smoothing,
         num_processes=args.num_processes,
         subjects=args.subjects)
