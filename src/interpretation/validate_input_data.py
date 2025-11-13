# src/interpretation/validate_input_data.py (KeyError fixed, All English)
#
# This is a new diagnostic script. After a training failure,
# it bypasses the model to directly visualize and validate
# whether the data (features, metadata) we provide to the model
# has any discernible correlation with the labels.
#

import os
import sys
import argparse
import h5py
import numpy as np
import matplotlib.pyplot as plt
import pywt
import pandas as pd

# --- Ensure config and other modules can be found ---
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_root)

from config import get_config

def _calculate_cwt_frequencies_khz(config):
    """
    (Copied from run_analysis.py and fixed)
    Calculates the physical frequency (in kHz) for each CWT scale based on the config.
    """
    # params dictionary is config['physical']
    params = config['physical'] 
    
    # --- [Core Fix]: Access from params directly, not params['physical'] ---
    cwt_freq_range_khz = params['cwt_freq_range_khz']
    cwt_wavelet_name = params['cwt_wavelet_name']
    sampling_rate_hz = params['sampling_rate_hz']
    cwt_scales_num = params['cwt_scales_num']
    # --- [Fix End] ---

    f_min_hz, f_max_hz = cwt_freq_range_khz[0] * 1000, cwt_freq_range_khz[1] * 1000
    central_freq = pywt.central_frequency(cwt_wavelet_name, precision=8)
    
    scale_max = central_freq * sampling_rate_hz / f_min_hz
    scale_min = central_freq * sampling_rate_hz / f_max_hz
    
    scales = np.geomspace(scale_min, scale_max, cwt_scales_num)
    
    frequencies_hz = pywt.scale2frequency(cwt_wavelet_name, scales) * sampling_rate_hz
    return frequencies_hz / 1000

def run_validation(config):
    """
    Main validation function: Loads the final data and generates
    CWT-vs-Label and Metadata-vs-Label plots.
    """
    array_id = config['array_id']
    print(f"--- [Starting Data Input Validation for Array {array_id}] ---")
    
    # 1. Load resources from config
    paths = config['paths']
    physical_params = config['physical']
    
    data_path = paths['training_ready_data']
    if not os.path.exists(data_path):
        print(f"Error: Training-ready data file not found: {data_path}")
        print(f"Please ensure you have successfully run the 'normalize' step for array {array_id}.")
        return
        
    print("Loading standardized validation set data (x_val, y_val, meta_val)...")
    with h5py.File(data_path, 'r') as hf:
        x_val = hf['x_val'][:]
        y_val = hf['y_val'][:]
        meta_val = hf['meta_val'][:]
    print(f"Data loaded. Total validation samples: {len(y_val)}")
    
    # 2. Find indices for extreme samples
    good_indices = np.where(y_val < 0.1)[0]
    poor_indices = np.where(y_val > 0.8)[0]
    
    print(f"  - Found 'Excellent' (CSI < 0.1) samples: {len(good_indices)}")
    print(f"  - Found 'Poor' (CSI > 0.8) samples: {len(poor_indices)}")
    
    if len(good_indices) < 3 or len(poor_indices) < 3:
        print("Warning: Fewer than 3 extreme samples, comparison might be limited.")
        if len(good_indices) == 0 or len(poor_indices) == 0:
            print("Error: At least one extreme category has 0 samples. Cannot generate plot.")
            return

    np.random.shuffle(good_indices)
    np.random.shuffle(poor_indices)
    
    sample_indices_good = good_indices[:3]
    sample_indices_poor = poor_indices[:3]

    # 3. Calculate axes
    print("Calculating physical axes (time and frequency)...")
    time_axis_ms = np.arange(physical_params['waveform_timesteps']) * (1 / physical_params['sampling_rate_hz']) * 1000
    freq_axis_khz = _calculate_cwt_frequencies_khz(config)

    # 4. Run Diagnostic Plot 1: CWT Features vs. Labels
    print("Plotting [Diagnostic 1]: CWT Features vs. Labels ...")
    plot_cwt_comparison(
        x_val, y_val, sample_indices_good, sample_indices_poor, 
        time_axis_ms, freq_axis_khz, config
    )
    
    # 5. Run Diagnostic Plot 2: Metadata vs. Labels
    print("Plotting [Diagnostic 2]: Metadata vs. Labels ...")
    plot_metadata_comparison(
        meta_val, good_indices, poor_indices, config
    )

    print(f"\n--- [Data Input Validation for Array {array_id} Complete] ---")
    print(f"Please check the two new plots saved in the '{paths['plot_dir']}' directory.")


def plot_cwt_comparison(x_val, y_val, good_idxs, poor_idxs, time_ms, freq_khz, config):
    """
    Diagnostic 1: Compare CWT scalograms for Good vs. Poor samples.
    """
    fig, axes = plt.subplots(2, 3, figsize=(24, 10), sharex=True, sharey=True)
    fig.suptitle(f"Diagnostic 1: CWT Features vs. Labels (Array {config['array_id']})\n(New Depth Range: {config['physical']['depth_range'][0]}-{config['physical']['depth_range'][1]} ft)", 
                 fontsize=22, y=0.98)

    extent = [time_ms.min(), time_ms.max(), freq_khz.min(), freq_khz.max()]

    # Plot Good Bond samples
    for i, idx in enumerate(good_idxs):
        ax = axes[0, i]
        im = ax.imshow(x_val[idx], aspect='auto', cmap='jet', origin='lower', extent=extent)
        ax.set_title(f"Good Bond Sample\nValidation Index: {idx}, True CSI = {y_val[idx]:.3f}", fontsize=14)
        if i == 0:
            ax.set_ylabel(f"Frequency (kHz)\n(CSI < 0.1)", fontsize=14)

    # Plot Poor Bond samples
    for i, idx in enumerate(poor_idxs):
        ax = axes[1, i]
        im = ax.imshow(x_val[idx], aspect='auto', cmap='jet', origin='lower', extent=extent)
        ax.set_title(f"Poor Bond Sample\nValidation Index: {idx}, True CSI = {y_val[idx]:.3f}", fontsize=14)
        ax.set_xlabel("Time (ms)", fontsize=14)
        if i == 0:
            ax.set_ylabel(f"Frequency (kHz)\n(CSI > 0.8)", fontsize=14)
            
    fig.colorbar(im, ax=axes.ravel().tolist(), orientation='vertical', fraction=0.05, pad=0.02)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
            
    output_path = os.path.join(config['paths']['plot_dir'], f'validate_input_CWT_vs_Label_array_{config["array_id"]}.png')
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  - Diagnostic 1 saved to: {output_path}")

def plot_metadata_comparison(meta_val, good_indices, poor_indices, config):
    """
    Diagnostic 2: Compare metadata distributions for Good vs. Poor samples.
    """
    fig, axes = plt.subplots(1, 3, figsize=(22, 7), sharey=True)
    fig.suptitle(f"Diagnostic 2: Metadata vs. Labels (Array {config['array_id']})\n(New Depth Range: {config['physical']['depth_range'][0]}-{config['physical']['depth_range'][1]} ft)", 
                 fontsize=20, y=0.98)
    
    meta_good = meta_val[good_indices, :]
    meta_poor = meta_val[poor_indices, :]
    
    bins = 30
    
    # Plot Normalized Inclination
    axes[0].hist(meta_good[:, 0], bins=bins, color='blue', alpha=0.7, label=f'Good (n={len(meta_good)})', density=True)
    axes[0].hist(meta_poor[:, 0], bins=bins, color='red', alpha=0.7, label=f'Poor (n={len(meta_poor)})', density=True)
    axes[0].set_title("Feature 1: Normalized Inclination (Inclination / 90)", fontsize=14)
    axes[0].set_xlabel("Value", fontsize=12)
    axes[0].set_ylabel("Density", fontsize=12)
    axes[0].legend()
    axes[0].grid(True, linestyle='--', alpha=0.5)

    # Plot Azimuth Sin
    axes[1].hist(meta_good[:, 1], bins=bins, color='blue', alpha=0.7, label=f'Good', density=True)
    axes[1].hist(meta_poor[:, 1], bins=bins, color='red', alpha=0.7, label=f'Poor', density=True)
    axes[1].set_title("Feature 2: Azimuth Sin (sin(azimuth))", fontsize=14)
    axes[1].set_xlabel("Value (-1 to 1)", fontsize=12)
    axes[1].legend()
    axes[1].grid(True, linestyle='--', alpha=0.5)
    
    # Plot Azimuth Cos
    axes[2].hist(meta_good[:, 2], bins=bins, color='blue', alpha=0.7, label=f'Good', density=True)
    axes[2].hist(meta_poor[:, 2], bins=bins, color='red', alpha=0.7, label=f'Poor', density=True)
    axes[2].set_title("Feature 3: Azimuth Cos (cos(azimuth))", fontsize=14)
    axes[2].set_xlabel("Value (-1 = Low Side, 1 = High Side)", fontsize=12)
    axes[2].legend()
    axes[2].grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    output_path = os.path.join(config['paths']['plot_dir'], f'validate_input_Metadata_vs_Label_array_{config["array_id"]}.png')
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  - Diagnostic 2 saved to: {output_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run diagnostic script to validate data inputs for a given array.")
    parser.add_argument(
        '--array',
        type=str,
        default='03',
        help="Specify the receiver array ID to analyze (e.g., '03', '07', '11')."
    )
    args = parser.parse_args()

    config = get_config(args.array)
    run_validation(config)