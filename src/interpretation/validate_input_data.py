# src/interpretation/validate_input_data.py (已回退到单一输入，仅对比CWT)

import os
import sys
import argparse
import h5py
import numpy as np
import matplotlib.pyplot as plt
import pywt
import pandas as pd

# --- 确保能找到 config 和其他模块 ---
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_root)

from config import get_config

def _calculate_cwt_frequencies_khz(config):
    params = config['physical']
    cwt_freq_range_khz = params['cwt_freq_range_khz']
    cwt_wavelet_name = params['cwt_wavelet_name']
    sampling_rate_hz = params['sampling_rate_hz']
    cwt_scales_num = params['cwt_scales_num']
    f_min_hz, f_max_hz = cwt_freq_range_khz[0] * 1000, cwt_freq_range_khz[1] * 1000
    central_freq = pywt.central_frequency(cwt_wavelet_name, precision=8)
    scale_max = central_freq * sampling_rate_hz / f_min_hz
    scale_min = central_freq * sampling_rate_hz / f_max_hz
    scales = np.geomspace(scale_min, scale_max, cwt_scales_num)
    frequencies_hz = pywt.scale2frequency(cwt_wavelet_name, scales) * sampling_rate_hz
    return frequencies_hz / 1000

def run_validation(config):
    array_id = config['array_id']
    print(f"--- [Starting Data Input Validation for Array {array_id}] ---")
    
    paths = config['paths']
    physical_params = config['physical']
    data_path = paths['training_ready_data']

    if not os.path.exists(data_path):
        print(f"Error: Training-ready data file not found: {data_path}")
        return
        
    print("Loading standardized validation set data (x_val, y_val)...")
    with h5py.File(data_path, 'r') as hf:
        x_val = hf['x_val'][:]
        y_val = hf['y_val'][:]
        # (移除了 meta_val 的加载)
    print(f"Data loaded. Total validation samples: {len(y_val)}")
    
    good_indices = np.where(y_val < 0.1)[0]
    poor_indices = np.where(y_val > 0.8)[0]
    
    print(f"  - Found 'Excellent' (CSI < 0.1) samples: {len(good_indices)}")
    print(f"  - Found 'Poor' (CSI > 0.8) samples: {len(poor_indices)}")

    if len(good_indices) < 3 or len(poor_indices) < 3:
        print("Warning: Fewer than 3 extreme samples, comparison might be limited.")
        if len(good_indices) == 0 or len(poor_indices) == 0:
            print("Error: At least one extreme category has 0 samples. Cannot generate plot.")
            return
            
    print("Calculating physical axes (time and frequency)...")
    time_axis_ms = np.arange(physical_params['waveform_timesteps']) * (1 / physical_params['sampling_rate_hz']) * 1000
    freq_axis_khz = _calculate_cwt_frequencies_khz(config)

    print("Plotting [Diagnostic]: CWT Features vs. Labels (Post-Correction)...")
    plot_cwt_comparison(
        x_val, y_val, good_indices, poor_indices, 
        time_axis_ms, freq_axis_khz, config
    )
    
    print(f"\n--- [Data Input Validation for Array {array_id} Complete] ---")


def plot_cwt_comparison(x_val, y_val, good_indices, poor_indices, time_ms, freq_khz, config):
    # 随机抽取3个
    sample_indices_good = np.random.choice(good_indices, 3, replace=False)
    sample_indices_poor = np.random.choice(poor_indices, 3, replace=False)

    fig, axes = plt.subplots(2, 3, figsize=(24, 10), sharex=True, sharey=True)
    fig.suptitle(f"Diagnostic: CWT Features vs. Labels (After Eccentricity Correction) (Array {config['array_id']})\n(Depth Range: {config['physical']['depth_range']} ft)", 
                 fontsize=22, y=0.98)

    extent = [time_ms.min(), time_ms.max(), freq_khz.min(), freq_khz.max()]

    for i, idx in enumerate(sample_indices_good):
        ax = axes[0, i]
        im = ax.imshow(x_val[idx], aspect='auto', cmap='jet', origin='lower', extent=extent)
        ax.set_title(f"Good Bond Sample\nValidation Index: {idx}, True CSI = {y_val[idx]:.3f}", fontsize=14)
        if i == 0:
            ax.set_ylabel(f"Frequency (kHz)\n(CSI < 0.1)", fontsize=14)

    for i, idx in enumerate(sample_indices_poor):
        ax = axes[1, i]
        im = ax.imshow(x_val[idx], aspect='auto', cmap='jet', origin='lower', extent=extent)
        ax.set_title(f"Poor Bond Sample\nValidation Index: {idx}, True CSI = {y_val[idx]:.3f}", fontsize=14)
        ax.set_xlabel("Time (ms)", fontsize=14)
        if i == 0:
            ax.set_ylabel(f"Frequency (kHz)\n(CSI > 0.8)", fontsize=14)
            
    fig.colorbar(im, ax=axes.ravel().tolist(), orientation='vertical', fraction=0.05, pad=0.02)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
            
    output_path = os.path.join(config['paths']['plot_dir'], f'validate_input_CWT_vs_Label_(Post-Correction).png')
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  - Diagnostic Plot saved to: {output_path}")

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