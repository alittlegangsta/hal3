# debug_mat_loader.py
#
# 这是一个独立的诊断脚本，用于“解剖” D2_XSI_RelBearing_Inclination.mat 文件。
# 它会告诉我们 scipy.io.loadmat 到底是如何解析这个文件的。

import scipy.io
import numpy as np
import os

# --- 配置 ---
# (请确保这个路径指向你的 .mat 文件)
ORIENTATION_PATH = os.path.join('data', 'raw', 'D2_XSI_RelBearing_Inclination.mat')
# --- 结束配置 ---

def analyze_mat_structure(data, indent=0):
    """
    递归打印出 .mat 文件中嵌套的数据结构。
    """
    prefix = "  " * indent
    
    if isinstance(data, dict):
        print(f"{prefix}类型: dict (共 {len(data)} 个键)")
        for key, value in data.items():
            if key.startswith('__'): # 忽略 __header__ 等
                continue
            print(f"{prefix}键: '{key}'")
            analyze_mat_structure(value, indent + 1)
            
    elif isinstance(data, np.ndarray):
        print(f"{prefix}类型: numpy.ndarray")
        print(f"{prefix}  形状 (Shape): {data.shape}")
        print(f"{prefix}  数据类型 (dtype): {data.dtype}")
        
        # 如果这是一个结构体数组 (struct array)
        if data.dtype.names:
            print(f"{prefix}  > 这是一个结构体数组 (Struct Array)，包含字段: {data.dtype.names}")
            # 深入第一个元素进行分析
            if data.size > 0:
                analyze_mat_structure(data[0], indent + 1)
                
        # 如果这是一个对象数组 (cell array)
        elif data.dtype == 'object' and data.size > 0:
            print(f"{prefix}  > 这是一个对象/单元数组 (Object/Cell Array)")
            # 深入第一个元素进行分析
            analyze_mat_structure(data.flat[0], indent + 1)
            
        # 如果这是一个普通数据数组
        elif data.dtype != 'object' and data.size > 5:
            print(f"{prefix}  > 这是一个数据数组。前5个值: {data.flatten()[:5]}")
        else:
            print(f"{prefix}  > 这是一个数据数组。值: {data}")

    elif isinstance(data, (int, float, str)):
        print(f"{prefix}类型: {type(data).__name__}, 值: {data}")
        
    elif isinstance(data, tuple) and data.dtype.names:
         print(f"{prefix}类型: numpy.void (可能是元组)，字段: {data.dtype.names}")
         for name in data.dtype.names:
             print(f"{prefix}字段: '{name}'")
             analyze_mat_structure(data[name], indent + 1)
    
    else:
        print(f"{prefix}类型: {type(data).__name__}")


# --- 主程序 ---
print(f"--- 正在解剖文件: {ORIENTATION_PATH} ---")
if not os.path.exists(ORIENTATION_PATH):
    print(f"!!! 错误: 找不到文件。请确保路径正确。")
else:
    try:
        # 1. 第一次尝试：使用 squeeze_me=True (像加载 CAST.mat 一样)
        print("\n--- 诊断 1: 使用 squeeze_me=True 加载 (推荐) ---")
        mat_data_squeezed = scipy.io.loadmat(ORIENTATION_PATH, squeeze_me=True)
        analyze_mat_structure(mat_data_squeezed)
        
        # 2. 第二次尝试：不使用 squeeze_me (你原始代码的方式)
        print("\n--- 诊断 2: 不使用 squeeze_me 加载 (旧方式) ---")
        mat_data_raw = scipy.io.loadmat(ORIENTATION_PATH, squeeze_me=False)
        analyze_mat_structure(mat_data_raw)

    except Exception as e:
        print(f"\n!!! 加载时发生错误: {e}")

print("\n--- 解剖完毕 ---")