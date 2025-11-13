# src/modeling/model.py (已应用“归一化+混合输入”的最终版)

import tensorflow as tf
from tensorflow.keras import layers, models

def se_block(input_tensor, ratio=8):
    """
    Squeeze-and-Excitation (SE) 注意力模块。
    """
    channels = input_tensor.shape[-1]
    se = layers.GlobalAveragePooling2D()(input_tensor)
    se = layers.Reshape((1, 1, channels))(se)
    se = layers.Dense(channels // ratio, activation='relu', kernel_initializer='he_normal', use_bias=False)(se)
    se = layers.Dense(channels, activation='sigmoid', kernel_initializer='he_normal', use_bias=False)(se)
    return layers.multiply([input_tensor, se])

def resnet_block(input_tensor, filters, kernel_size=(3, 3)):
    """
    带有SE注意力机制的残差模块 (SE-ResNet Block)。
    """
    # 主路径
    x = layers.Conv2D(filters, kernel_size, padding='same')(input_tensor)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    
    x = layers.Conv2D(filters, kernel_size, padding='same')(x)
    x = layers.BatchNormalization()(x)

    # 引入SE模块
    x = se_block(x)
    
    # 短路连接 (Residual Connection)
    if input_tensor.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, (1, 1), padding='same')(input_tensor)
    else:
        shortcut = input_tensor
        
    x = layers.add([x, shortcut])
    x = layers.ReLU()(x)
    return x

# --- [核心修正]：修改函数签名和模型结构 ---
def build_cnn_regressor(input_shape, metadata_shape=(3,)):
    """
    构建一个基于SE-ResNet的、混合输入的CNN回归模型。
    """
    # --- 输入1：尺度图 ---
    scalogram_input = layers.Input(shape=input_shape, name="scalogram_input")
    
    # --- 输入2：元数据 (norm_incl, az_sin, az_cos) ---
    metadata_input = layers.Input(shape=metadata_shape, name="metadata_input")

    # --- SE-ResNet 主体 (处理尺度图) ---
    x = layers.Conv2D(64, (7, 7), strides=(2, 2), padding='same')(scalogram_input)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D((3, 3), strides=(2, 2), padding='same')(x)

    x = resnet_block(x, 64)
    x = resnet_block(x, 64)
    x = resnet_block(x, 128) 
    x = layers.MaxPooling2D((2, 2))(x)
    x = resnet_block(x, 256)
    x = resnet_block(x, 256)
    
    # 回归头 (来自CWT)
    x_gap = layers.GlobalAveragePooling2D()(x)
    
    # --- [核心修正]：为元数据添加一个小型处理分支 ---
    meta_features = layers.Dense(16, activation='relu', name='meta_branch')(metadata_input)
    # --- [修正结束] ---
    
    # --- [核心修正]：拼接 (Concatenate) ---
    # 将CWT的全局特征与 (处理后的) 元数据特征拼接
    combined_features = layers.concatenate([x_gap, meta_features])
    
    # --- 最终的MLP头 (作用于拼接后的特征) ---
    x = layers.Dense(128, activation='relu')(combined_features)
    x = layers.Dropout(0.5)(x)
    
    # 输出层
    output = layers.Dense(1, activation='sigmoid')(x)

    # [核心修正]：模型现在有两个输入
    model = models.Model(inputs=[scalogram_input, metadata_input], outputs=output)
    
    return model
# --- [修正结束] ---