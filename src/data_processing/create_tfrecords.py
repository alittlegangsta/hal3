# src/data_processing/create_tfrecords.py (已应用“方案B：混合输入”的最终版)

import os
import sys
import h5py
import numpy as np
import pandas as pd
import tensorflow as tf
from tqdm import tqdm

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
# 注意：我们不再从config.py直接导入路径，因为它们将通过函数参数传入

# --- TFRecord 转换辅助函数 ---
def _bytes_feature(value):
    """返回一个 bytes_list from a string / byte."""
    if isinstance(value, type(tf.constant(0))):
        value = value.numpy()
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))

def _float_feature(value):
    """返回一个 float_list from a float / double."""
    return tf.train.Feature(float_list=tf.train.FloatList(value=[value]))

# --- [核心修正]：新增 helper ---
def _float_list_feature(value):
    """返回一个 float_list from a list of floats."""
    return tf.train.Feature(float_list=tf.train.FloatList(value=value))
# --- [修正结束] ---

# --- [核心修正]：修改函数签名以接受元数据 ---
def serialize_example(feature, label, metadata_features):
    """创建一个 tf.train.Example message a tf.train.Example message."""
    feature_bytes = tf.io.serialize_tensor(feature)
    feature_proto = {
        'feature': _bytes_feature(feature_bytes),
        'label': _float_feature(label),
        'metadata': _float_list_feature(metadata_features) # <-- 新增
    }
    example_proto = tf.train.Example(features=tf.train.Features(feature=feature_proto))
    return example_proto.SerializeToString()
# --- [修正结束] ---

def convert_to_tfrecord(config, indices, output_path, dataset_type):
    """
    将HDF5中指定索引的数据集转换为TFRecord格式。
    现在从 config 字典获取输入文件路径。
    """
    h5_path = config['paths']['training_ready_data']
    print(f"开始转换 {len(indices)} 个 {dataset_type} 样本从 {os.path.basename(h5_path)}...")
    
    with h5py.File(h5_path, 'r') as hf:
        # 数据集名称在 HDF5 文件中是 'x_train', 'y_train', 'x_val', 'y_val'
        features_dset = hf[f'x_{dataset_type}']
        labels_dset = hf[f'y_{dataset_type}']
        # --- [核心修正]：加载元数据集 ---
        metadata_dset = hf[f'meta_{dataset_type}']
        # --- [修正结束] ---
        
        with tf.io.TFRecordWriter(output_path) as writer:
            for i in tqdm(range(len(indices)), desc=f"Writing {dataset_type} TFRecords for array_{config['array_id']}"):
                idx = indices[i]
                feature_sample = features_dset[idx, :, :]
                label_sample = labels_dset[idx]
                # --- [核心修正]：获取元数据样本 ---
                metadata_sample = metadata_dset[idx, :] # Shape [2,]
                # --- [修正结束] ---
                
                # --- [核心修正]：传递元数据 ---
                example = serialize_example(feature_sample, label_sample, metadata_sample)
                writer.write(example)
    
    print(f"{dataset_type} 数据集已成功写入到: {output_path}")

def run_tfrecord_conversion(config):
    """
    执行HDF5到TFRecord的转换流程，并在训练集上进行平衡采样。
    
    Args:
        config (dict): 从 get_config() 函数生成的配置字典。
    """
    paths = config['paths']
    training_ready_path = paths['training_ready_data']
    tfrecord_train_path = paths['tfrecord_train']
    tfrecord_val_path = paths['tfrecord_val']
    
    # 确保 03_training_ready.h5 存在 (它现在包含 meta_train / meta_val)
    if not os.path.exists(training_ready_path):
        print(f"错误: 未找到训练就绪文件 {training_ready_path}")
        print("请先运行 'normalize' 步骤。")
        return
        
    print(f"为阵列 '{config['array_id']}' 加载标签和索引...")
    
    with h5py.File(training_ready_path, 'r') as hf:
        y_train_all = hf['y_train'][:]
        y_val_all = hf['y_val'][:]
    
    # --- 核心：对训练集进行平衡重采样 ---
    print("\n--- 开始对训练集进行平衡重采样 ---")
    df_train = pd.DataFrame({
        'original_index': np.arange(len(y_train_all)), 
        'csi': y_train_all
    })
    
    num_bins = 10
    df_train['bin'] = pd.cut(df_train['csi'], bins=num_bins, labels=False, include_lowest=True)
    
    bin_counts = df_train['bin'].value_counts()
    min_bin_size = bin_counts.min()
    print(f"CSI值被分为 {num_bins} 个箱子。")
    print(f"样本量最少的箱子有 {min_bin_size} 个样本。将以此为基准进行采样。")
    
    balanced_indices = []
    for bin_id in range(num_bins):
        if bin_counts.get(bin_id, 0) > 0:
            bin_samples = df_train[df_train['bin'] == bin_id]
            sample_size = min(min_bin_size, len(bin_samples))
            balanced_indices.extend(
                bin_samples.sample(sample_size, random_state=42)['original_index'].tolist()
            )
            
    np.random.shuffle(balanced_indices)
    print(f"重采样后，新的平衡训练集大小为: {len(balanced_indices)} 个样本。\n")
    
    # --- 使用新的、平衡的索引来创建TFRecord文件 ---
    
    if not os.path.exists(tfrecord_train_path):
        convert_to_tfrecord(config, balanced_indices, tfrecord_train_path, 'train')
    else:
        print(f"TFRecord训练文件已存在于 {tfrecord_train_path}, 跳过。")

    if not os.path.exists(tfrecord_val_path):
        val_original_indices = np.arange(len(y_val_all))
        convert_to_tfrecord(config, val_original_indices, tfrecord_val_path, 'val')
    else:
        print(f"TFRecord验证文件已存在于 {tfrecord_val_path}, 跳过。")

# --- 用于直接运行此脚本进行调试 (可选) ---
if __name__ == '__main__':
    print("【调试模式】")
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from config import get_config
    
    test_array_id = '03' 
    print(f"为阵列 {test_array_id} 生成TFRecord文件...")
    debug_config = get_config(test_array_id)
    run_tfrecord_conversion(debug_config)