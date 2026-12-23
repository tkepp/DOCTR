#!/usr/bin/env python
"""
preprocess_selffoct_stage1.py

Author: msseibel
Description: First SELFF-OCT pre-processing stage (vignetting correction,
logarithmic scaling, percentile clipping). Turns the reconstructed SELFF-OCT
volumes (.ac.rec) into SELFF-OCT-preproc_v1.

The reconstructed .ac.rec files are not part of the published DOCTR dataset.
This script documents how the SELFF-OCT-preproc_v1 `data.nii.gz` files were created.

Expected input:
    <RAW_DATA_DIR>/<SUBJECT>/HomeOCT/reconstructed/<SESSION>/Series<SERIES>/reconstructed/<SESSION>_Series<SERIES>.ac.rec
    with the accompanying .ac.rec.mhd and .report.toml files next to it, and
    <VOLUME_LIST>: CSV with the columns subject, session, series
    (one row per selected volume, i.e. one per eye).
Output layout (same as the published dataset):
    <OUTPUT_DIR>/<SUBJECT>/<EYE>/SELFF-OCT-preproc_v1/data.nii.gz

Usage:
    python preprocess_selffoct_stage1.py --raw_dir <RAW_DATA_DIR> \
        --volume_list <VOLUME_LIST> --out_dir <OUTPUT_DIR>
"""
import argparse
import multiprocessing as mp
import os
from functools import partial
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
import toml
import tqdm
from lmfit import Model
from scipy import ndimage

# Placeholders: replace with your own paths or pass them on the command line.
RAW_DATA_DIR = "/path/to/raw_data"              # folder with one sub-folder per subject
VOLUME_LIST = "/path/to/selected_volumes.csv"   # columns: subject, session, series
OUTPUT_DIR = "/path/to/output"


def read_rec_ac(fname: str, image_size: List[int]) -> np.ndarray:
    """
    Read a .rec.ac file and return the volume data.

    Args:
        fname: Path to the .rec.ac file
        image_size: List of dimensions [lateral, ascan, bscan]

    Returns:
        Volume data reshaped to (bscan, ascan, lateral)
    """
    with open(fname, "r") as fid:
        vol = np.fromfile(fid, dtype='<f')
    vol = vol.reshape(*image_size, order='F')
    vol = vol[:, :, ::-1]
    vol = np.transpose(vol, (1, 2, 0))  # (lateral, bscan, ascan) -> (bscan, ascan, lateral)
    return vol


def load_file(fname_acrec: str) -> Tuple[np.ndarray, Dict, Dict]:
    """
    Load data, metadata (.mhd) and the reconstruction report (.toml) of an .ac.rec file.

    Returns:
        data: Volume array with shape (bscan, ascan, lateral)
        mhd: Dictionary of metadata from the .mhd file
        parsed_toml: Dictionary of the .report.toml file
    """
    with open(str(fname_acrec) + '.mhd', 'r') as f:
        mhd = f.readlines()
    mhd = {line.split('=')[0].strip(): line.split('=')[1].strip() for line in mhd}
    image_size = [int(el) for el in mhd['DimSize'].split(' ')]
    if image_size != [1280, 720, 200]:
        print('Problematic file: ', fname_acrec)
        print('Reason: Unexpected image size: ', image_size)
    data = read_rec_ac(fname_acrec, image_size)  # shape: 720, 200, 1280

    toml_fname = str(fname_acrec).replace('ac.rec', 'report.toml')
    if not os.path.isfile(toml_fname):
        raise FileNotFoundError(f'No report.toml next to {fname_acrec}')
    with open(toml_fname, 'r') as f:
        parsed_toml = toml.loads(f.read())
    return data, mhd, parsed_toml


def gaussian_2d(x: np.ndarray, y: np.ndarray, a: float, x0: float, y0: float,
                sigma_x: float, sigma_y: float) -> np.ndarray:
    """2D Gaussian function for vignetting correction."""
    return a * np.exp(-((x - x0)**2 / (2 * sigma_x**2) + (y - y0)**2 / (2 * sigma_y**2)))


initial_params = {
    'a': 1.0,
    'x0': 0.0,
    'y0': 0.0,
    'sigma_x': 1.0,
    'sigma_y': 1.0
}


class VignettingCorrection:
    """
    Corrects vignetting artifacts in OCT images using 2D Gaussian fitting.
    """

    def __init__(self, function: callable, p0: Dict[str, float]):
        """
        Args:
            function: 2D function to fit (e.g., gaussian_2d)
            p0: Dictionary of initial parameter values
        """
        self.function = function
        self.p0 = p0

    def get_smooth_max(self, prepared_image: Optional[np.ndarray] = None) -> float:
        if not hasattr(self, 'smooth_max'):
            self.smooth_max = prepared_image.max()
        return self.smooth_max

    def prepare_image(self, data):
        noisy_smooth_lateral = data[:, :20].mean(axis=1)
        kernel = np.ones((10, 10))
        kernel /= kernel.sum()
        noisy_smooth_lateral = ndimage.convolve(noisy_smooth_lateral, kernel, mode='constant')
        # Crop border because it does not follow the Gaussian intensity profile
        noisy_smooth_lateral = noisy_smooth_lateral[50:-50, 50:-50]
        vmax = self.get_smooth_max(noisy_smooth_lateral)
        noisy_smooth_lateral = noisy_smooth_lateral / vmax
        return noisy_smooth_lateral

    def get_grid(self, image_size: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create normalized coordinate grid for the image.

        Args:
            image_size: (height, width) of the image

        Returns:
            Tuple of (x, y) coordinate arrays, flattened and normalized to [-1, 1]
        """
        grid_cropped = np.meshgrid(
            np.arange(image_size[1]),
            np.arange(image_size[0])
        )
        # Normalize grid to -1,1
        grid_cropped = [2 * el / np.max(el) - 1 for el in grid_cropped]
        grid_cropped = np.stack(grid_cropped).astype(np.float32)

        # Flatten the grid and data for fitting
        x = grid_cropped[0].flatten()
        y = grid_cropped[1].flatten()
        return x, y

    def estimate_params(self, data: np.ndarray) -> Dict[str, float]:
        """
        Estimate vignetting correction parameters by fitting to the data.

        Args:
            data: Raw volume data as read from the .ac.rec file

        Returns:
            Dictionary of fitted parameter values
        """
        noisy_smooth_lateral = self.prepare_image(data)

        x, y = self.get_grid(noisy_smooth_lateral.shape)
        z = noisy_smooth_lateral.flatten()

        # Create an lmfit model based on the function
        model = Model(self.function, independent_vars=['x', 'y'])

        # Define initial parameter values
        params = model.make_params()
        for param_name in self.p0.keys():
            params[param_name].set(value=self.p0[param_name])

        # Fit the model to the data
        result = model.fit(z, x=x, y=y, params=params)

        if not result.success:
            print("Fit failed. Returning initial parameters.")
            return {k: v.value for k, v in params.items()}

        return result.best_values


def _plot(img_slice: np.ndarray, dpi: int) -> Tuple[plt.Figure, plt.Axes]:
    """Create a matplotlib figure for an image slice without padding."""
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
    """Create and save plots along all three axes with guiding lines."""
    dpi = 100
    fig, ax = _plot(data[z_middle], dpi)
    ax.axhline(y=x_middle, color='r', linestyle='--')
    if title is not None:
        plt.savefig(title + '_z_middle_w_guiding.png', dpi=dpi, bbox_inches=None, pad_inches=0)

    fig, ax = _plot(data[:, x_middle], dpi)
    ax.axhline(y=z_middle, color='r', linestyle='--')
    ax.axvline(x=y_middle, color='r', linestyle='--')
    if title is not None:
        plt.savefig(title + '_x_middle_w_guiding.png', dpi=dpi, bbox_inches=None, pad_inches=0)

    fig, ax = _plot(data[:, :, y_middle].T, dpi)
    if title is not None:
        plt.savefig(title + '_y_middle.png', dpi=dpi, bbox_inches=None, pad_inches=0)
    plt.close('all')


def savesitk(arr: np.ndarray, spacing: Tuple[float, float, float], fname_out: str) -> None:
    """Save numpy array as NIfTI file with spacing information."""
    data = sitk.GetImageFromArray(arr)
    data.SetSpacing(spacing)
    sitk.WriteImage(data, fileName=fname_out)


def _save_step(data, step, spacing, figure_dir, name, z_middle, x_middle, y_middle):
    """Saves the three center slices and the normalised volume of one processing step."""
    _plot_3axis(data, z_middle, x_middle, y_middle, title=os.path.join(figure_dir, f'{name}_{step}'))
    min_dr, max_dr = data.min(), data.max()
    savesitk((data.astype(np.float32) - min_dr) / (max_dr - min_dr), spacing,
             os.path.join(figure_dir, f'{name}_{step}.nii.gz'))


def process(fname: str,
            show_figures: bool = False,
            figure_dir: Optional[str] = None,
            name: str = '') -> Tuple[sitk.Image, str]:
    """
    Process a single SELFF-OCT volume: vignetting correction, log scaling and percentile clipping.

    Args:
        fname: Path to the .ac.rec file
        show_figures: Whether to save diagnostic figures and intermediate volumes
        figure_dir: Directory for the diagnostic output (only used if show_figures)
        name: Prefix for the diagnostic file names, e.g. '002_OD'

    Returns:
        Tuple of (processed SimpleITK image, eye laterality string)
    """
    print('File: ', fname)
    data, mhd, parsed_toml = load_file(fname)
    print('Meta Data: ', mhd, sep='\n')
    assert mhd['DimSize'] == '1280 720 200'
    assert mhd['ElementSpacing'] == '2.5215 3.39128 5.6391'

    sitk_shape = (1280, 200, 720)
    assert data.shape == sitk_shape[::-1], f"Shape: {data.shape}"
    sitk_home_oct_spacing = (2.5215, 5.6391, 3.39128)

    x_middle = 110
    z_middle, y_middle = data.shape[0] // 2, data.shape[2] // 2
    save = partial(_save_step, spacing=sitk_home_oct_spacing, figure_dir=figure_dir, name=name,
                   z_middle=z_middle, x_middle=x_middle, y_middle=y_middle)

    data_raw = data.copy()
    if show_figures:
        save(data_raw, '0_raw_data')

    # Vignetting correction: divide by a 2D Gaussian fitted to the en-face intensity profile.
    vc = VignettingCorrection(gaussian_2d, initial_params)
    opt_params = vc.estimate_params(data_raw.astype(np.float32))
    data_raw_grid = vc.get_grid(data_raw[:, 0].shape)
    intensity2d = gaussian_2d(data_raw_grid[0], data_raw_grid[1], **opt_params)
    intensity2d = intensity2d.reshape(data_raw[:, 0].shape)
    data = data_raw / intensity2d[:, None]
    if show_figures:
        save(data, '1_vignetting_corrected')

    data = np.log(data + 1e-5)
    if show_figures:
        save(data, '2_vignetting_corrected_log')

    vmin, vmax = np.percentile(data, (0.5, 99.9))
    data = np.clip(data, vmin, vmax)
    if show_figures:
        save(data, '3_clipped')

    sitk_arr = sitk.GetImageFromArray(data)  # sitk flips axis 0 and 2
    sitk_arr.SetSpacing((np.array(sitk_home_oct_spacing) / 1000.0).tolist())  # um -> mm
    sitk_arr.SetMetaData('device', 'homeoct_v6')
    for k, v in mhd.items():
        sitk_arr.SetMetaData('recon_' + k, v)
    for k, v in parsed_toml.items():
        sitk_arr.SetMetaData('recon_' + k, str(v))
    eye = parsed_toml['meta']['laterality']
    return sitk_arr, eye


def process_single_file(row: Dict[str, Any], raw_dir: str, out_dir: str, show_figures: bool) -> Dict[str, Any]:
    """Process one selected volume - wrapper function for multiprocessing."""
    sub_id = f"{int(row['subject']):03d}"
    session = row['session']
    series = "0" + str(row['series'])
    fname = os.path.join(raw_dir, sub_id, 'HomeOCT', 'reconstructed', str(session), f'Series{series}',
                         'reconstructed', f'{session}_Series{series}.ac.rec')
    try:
        if not os.path.isfile(fname):
            raise FileNotFoundError(f'File does not exist: {fname}')
        print('Processing: ', sub_id, session, series)
        sitk_arr, eye = process(fname, show_figures=show_figures,
                                figure_dir=os.path.join(out_dir, 'figures', 'preprocessing'),
                                name=f'{sub_id}_{session}_{series}')
        directory = os.path.join(out_dir, sub_id, eye, 'SELFF-OCT-preproc_v1')
        os.makedirs(directory, exist_ok=True)
        sitk.WriteImage(sitk_arr, fileName=os.path.join(directory, 'data.nii.gz'))
        return {'subject': sub_id, 'session': session, 'series': row['series'], 'eye': eye, 'error': False, 'message': None}
    except Exception as e:
        print(f'Error processing {sub_id}, {session}, {series}: ', e)
        return {'subject': sub_id, 'session': session, 'series': row['series'], 'eye': None, 'error': True, 'message': str(e)}


def main(raw_dir: str, volume_list: str, out_dir: str,
         show_figures: bool = False, num_processes: Optional[int] = None) -> None:
    """
    Batch processing of the selected SELFF-OCT volumes.

    Args:
        raw_dir: Root of the reconstructed SELFF-OCT data
        volume_list: CSV with the columns subject, session, series
        out_dir: Output root; results go to <SUBJECT>/<EYE>/SELFF-OCT-preproc_v1/
        show_figures: Whether to save diagnostic figures
        num_processes: Number of parallel processes (defaults to min(8, num_files))
    """
    meta = pd.read_csv(volume_list)
    missing = {'subject', 'session', 'series'} - set(meta.columns)
    if missing:
        raise ValueError(f'{volume_list} is missing the columns {sorted(missing)}')
    print("Number of files: ", len(meta))
    print('Subjects: ', meta['subject'].nunique())

    os.makedirs(out_dir, exist_ok=True)
    if show_figures:
        os.makedirs(os.path.join(out_dir, 'figures', 'preprocessing'), exist_ok=True)

    if num_processes is None:
        num_processes = min(8, len(meta))
    num_processes = max(1, min(num_processes, len(meta), mp.cpu_count()))
    print(f"Using {num_processes} parallel processes for preprocessing.")

    rows = meta.to_dict(orient='records')
    process_func = partial(process_single_file, raw_dir=raw_dir, out_dir=out_dir, show_figures=show_figures)
    with mp.Pool(processes=num_processes) as pool:
        results = list(tqdm.tqdm(pool.imap(process_func, rows), total=len(rows), desc="Processing files"))

    results = pd.DataFrame(results)
    results.to_csv(os.path.join(out_dir, 'processing_results.csv'), index=False)
    print(f"Processing complete: {(~results['error']).sum()} of {len(results)} volumes written. "
          f"Results saved to {out_dir}/processing_results.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="First SELFF-OCT pre-processing stage (.ac.rec -> SELFF-OCT-preproc_v1).")
    parser.add_argument("--raw_dir", type=str, default=RAW_DATA_DIR)
    parser.add_argument("--volume_list", type=str, default=VOLUME_LIST)
    parser.add_argument("--out_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--num_processes", type=int, default=8)
    parser.add_argument("--show_figures", action="store_true")
    args = parser.parse_args()
    main(args.raw_dir, args.volume_list, args.out_dir,
         show_figures=args.show_figures, num_processes=args.num_processes)
