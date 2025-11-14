# src/interpretation/validate_pipeline_data.py
#
# (这是一个全新的脚本，用于全面验证数据流水线)
# 
# 目的：
# 1. 验证井斜角 (Inc) 和相对方位 (RelBearing) 是否已从 .mat 文件正确加载并插值。
# 2. 验证这些元数据是否已正确转换为 (incl_norm, az_sin, az_cos)。
# 3. 验证最终进入模型的 CWT 特征和元数据是否与标签 (CSI) 存在相关性。
#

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
    """
    (从 run_analysis.py 复制)
    """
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

def run_full_validation(config):
    """
    运行所有验证步骤并生成多个图表。
    """
    array_id = config['array_id']
    print(f"--- [Starting FULL Pipeline Validation for Array {array_id}] ---")
    
    # 1. 定义路径
    paths = config['paths']
    physical_params = config['physical']
    
    aligned_data_path = paths['aligned_data']
    training_ready_path = paths['training_ready_data']
    plot_dir = paths['plot_dir']

    # 2. 检查文件是否存在
    if not os.path.exists(aligned_data_path):
        print(f"Error: Aligned data file not found: {aligned_data_path}")
        print(f"Please run 'preprocess' step first.")
        return
        
    if not os.path.exists(training_ready_path):
        print(f"Error: Training-ready data file not found: {training_ready_path}")
        print(f"Please run 'normalize' step first.")
        return

    # 3. 加载数据
    print("Loading intermediate data (01_aligned_waveforms.h5)...")
    with h5py.File(aligned_data_path, 'r') as hf:
        # metadata [depth, rec_idx, norm_incl, az_sin, az_cos]
        # (N, 5)
        intermediate_meta = hf['metadata'][:]
        
    print("Loading final data (03_training_ready.h5)...")
    with h5py.File(training_ready_path, 'r') as hf:
        x_val = hf['x_val'][:]
        y_val = hf['y_val'][:]
        meta_val = hf['meta_val'][:]
    
    print(f"Data loaded. Total validation samples: {len(y_val)}")

    # 4. 提取用于绘图的数据
    # 从 '01_aligned...' 文件中提取深度和 *归一化* 的井斜角
    depth_axis = intermediate_meta[:, 0]
    norm_incl_original = intermediate_meta[:, 2]
    # (去重，以得到每个深度的唯一值)
    unique_depths, unique_indices = np.unique(depth_axis, return_index=True)
    unique_norm_incl = norm_incl_original[unique_indices]
    
    # 从 '03_training_ready...' 文件中提取最终的元数据和标签
    good_indices = np.where(y_val < 0.1)[0]
    poor_indices = np.where(y_val > 0.8)[0]
    
    print(f"  - Found 'Excellent' (CSI < 0.1) samples: {len(good_indices)}")
    print(f"  - Found 'Poor' (CSI > 0.8) samples: {len(poor_indices)}")

    if len(good_indices) < 3 or len(poor_indices) < 3:
        print("Warning: Not enough extreme samples to plot comparisons.")
        # 即使样本少，也继续运行
        if len(good_indices) == 0 or len(poor_indices) == 0:
            print("Error: At least one extreme category has 0 samples. Cannot generate comparison plots.")
            return

    # 5. 计算 CWT 坐标轴
    time_axis_ms = np.arange(physical_params['waveform_timesteps']) * (1 / physical_params['sampling_rate_hz']) * 1000
    freq_axis_khz = _calculate_cwt_frequencies_khz(config)

    # --- 开始绘图 ---
    
    # 绘图 1: 验证井斜角 (Inclination) 加载
    print("Plotting [Check 1]: Loaded Inclination vs. Depth...")
    plot_inclination_check(unique_depths, unique_norm_incl, config)

    # 绘图 2: CWT 特征 vs 标签
    print("Plotting [Check 2]: CWT Features vs. Labels...")
    plot_cwt_comparison(
        x_val, y_val, good_indices, poor_indices, 
        time_axis_ms, freq_axis_khz, config
    )
    
    # 绘图 3: 最终元数据 vs 标签
    print("Plotting [Check 3]: Final Metadata vs. Labels...")
    plot_metadata_comparison(
        meta_val, good_indices, poor_indices, config
    )

    print(f"\n--- [Pipeline Validation for Array {array_id} Complete] ---")
    print(f"Please check the (3) new plots in '{plot_dir}'.")


def plot_inclination_check(depths, norm_inclinations, config):
    """
    (新) 检查1: 绘制加载和插值后的井斜角，以验证 Bug 已修复。
    """
    # 将归一化的井斜角反推回原始度数
    original_inclinations = norm_inclinations * 90.0
    
    fig, ax = plt.subplots(figsize=(15, 7))
    ax.plot(depths, original_inclinations, 'b-', label='Interpolated Inclination')
    ax.set_title(f"Check 1: Loaded & Interpolated Inclination vs. Depth (Array {config['array_id']})", fontsize=16)
    ax.set_xlabel(f"Depth (ft) - Range: {config['physical']['depth_range']}", fontsize=12)
    ax.set_ylabel("Inclination (Degrees)", fontsize=12)
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.6)
    
    output_path = os.path.join(config['paths']['plot_dir'], f'validate_pipeline_01_inclination_check.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  - Check 1 (Inclination) saved to: {output_path}")

def plot_cwt_comparison(x_val, y_val, good_indices, poor_indices, time_ms, freq_khz, config):
    """
    (新) 检查2: 对比 极好 vs 极差 样本的CWT尺度图。
    """
    # 随机抽取3个
    sample_indices_good = np.random.choice(good_indices, 3, replace=False)
    sample_indices_poor = np.random.choice(poor_indices, 3, replace=False)

    fig, axes = plt.subplots(2, 3, figsize=(24, 10), sharex=True, sharey=True)
    fig.suptitle(f"Check 2: CWT Features vs. Labels (Array {config['array_id']})\n(Depth Range: {config['physical']['depth_range']} ft)", 
                 fontsize=22, y=0.98)

    extent = [time_ms.min(), time_ms.max(), freq_khz.min(), freq_khz.max()]

    # 绘制良好胶结的样本
    for i, idx in enumerate(sample_indices_good):
        ax = axes[0, i]
        im = ax.imshow(x_val[idx], aspect='auto', cmap='jet', origin='lower', extent=extent)
        ax.set_title(f"Good Bond Sample\nValidation Index: {idx}, True CSI = {y_val[idx]:.3f}", fontsize=14)
        if i == 0:
            ax.set_ylabel(f"Frequency (kHz)\n(CSI < 0.1)", fontsize=14)

    # 绘制严重窜槽的样本
    for i, idx in enumerate(sample_indices_poor):
        ax = axes[1, i]
        im = ax.imshow(x_val[idx], aspect='auto', cmap='jet', origin='lower', extent=extent)
        ax.set_title(f"Poor Bond Sample\nValidation Index: {idx}, True CSI = {y_val[idx]:.3f}", fontsize=14)
        ax.set_xlabel("Time (ms)", fontsize=14)
        if i == 0:
            ax.set_ylabel(f"Frequency (kHz)\n(CSI > 0.8)", fontsize=14)
            
    fig.colorbar(im, ax=axes.ravel().tolist(), orientation='vertical', fraction=0.05, pad=0.02)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
            
    output_path = os.path.join(config['paths']['plot_dir'], f'validate_pipeline_02_CWT_vs_Label.png')
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  - Check 2 (CWT vs Label) saved to: {output_path}")

def plot_metadata_comparison(meta_val, good_indices, poor_indices, config):
    """
    (新) 检查3: 对比 极好 vs 极差 样本的 *最终* 元数据分布。
    """
    fig, axes = plt.subplots(1, 3, figsize=(22, 7), sharey=True)
    fig.suptitle(f"Check 3: Final Metadata vs. Labels (Array {config['array_id']})\n(Depth Range: {config['physical']['depth_range']} ft)", 
                 fontsize=20, y=0.98)
    
    meta_good = meta_val[good_indices, :]
    meta_poor = meta_val[poor_indices, :]
    
    bins = 30
    
    # 绘制 归一化井斜角
    axes[0].hist(meta_good[:, 0], bins=bins, color='blue', alpha=0.7, label=f'Good (n={len(good_indices)})', density=True)
    axes[0].hist(meta_poor[:, 0], bins=bins, color='red', alpha=0.7, label=f'Poor (n={len(poor_indices)})', density=True)
    axes[0].set_title("Feature 1: Normalized Inclination (Inclination / 90)", fontsize=14)
    axes[0].set_xlabel("Value", fontsize=12)
    axes[0].set_ylabel("Density", fontsize=12)
    axes[0].legend()
    axes[0].grid(True, linestyle='--', alpha=0.5)

    # 绘制 方位 Sin
    axes[1].hist(meta_good[:, 1], bins=bins, color='blue', alpha=0.7, label=f'Good', density=True)
    axes[1].hist(meta_poor[:, 1], bins=bins, color='red', alpha=0.7, label=f'Poor', density=True)
    axes[1].set_title("Feature 2: Azimuth Sin (sin(azimuth))", fontsize=14)
    axes[1].set_xlabel("Value (-1 to 1)", fontsize=12)
    axes[1].legend()
    axes[1].grid(True, linestyle='--', alpha=0.5)
    
    # 绘制 方位 Cos
    axes[2].hist(meta_good[:, 2], bins=bins, color='blue', alpha=0.7, label=f'Good', density=True)
    axes[2].hist(meta_poor[:, 2], bins=bins, color='red', alpha=0.7, label=f'Poor', density=True)
    axes[2].set_title("Feature 3: Azimuth Cos (cos(azimuth))", fontsize=14)
    axes[2].set_xlabel("Value (-1 = Low Side, 1 = High Side)", fontsize=12)
    axes[2].legend()
    axes[2].grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    output_path = os.path.join(config['paths']['plot_dir'], f'validate_pipeline_03_Metadata_vs_Label.png')
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  - Check 3 (Metadata vs Label) saved to: {output_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run full pipeline diagnostic script for a given array.")
    parser.add_argument(
        '--array',
        type=str,
        default='03',
        help="Specify the receiver array ID to analyze (e.g., '03', '07', '11')."
    )
    args = parser.parse_args()

    config = get_config(args.array)
    run_full_validation(config)