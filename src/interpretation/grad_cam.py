# src/interpretation/grad_cam.py (已修正为支持双输入模型)

import tensorflow as tf
import numpy as np
import matplotlib.cm as cm
from scipy.ndimage import zoom

# --- [核心修正]：修改函数签名以接受元数据 ---
def make_gradcam_heatmap(img_array, meta_array, model, last_conv_layer_name):
    """
    为给定的(混合输入)图像和模型生成Grad-CAM热力图。
    """
    
    # --- [核心修正]：Grad-CAM模型现在必须包含两个输入 ---
    grad_model = tf.keras.models.Model(
        [model.inputs[0], model.inputs[1]], # 两个输入
        [model.get_layer(last_conv_layer_name).output, model.output]
    )
    
    with tf.GradientTape() as tape:
        # --- [核心修正]：传递两个输入 ---
        last_conv_layer_output, preds = grad_model([img_array, meta_array])
        class_channel = preds[0]

    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()

def superimpose_gradcam(img, heatmap, alpha=0.5):
    """
    将热力图平滑放大并叠加到原始尺度图上。(此函数无需修改)
    """
    heatmap_resized = zoom(heatmap, (img.shape[0] / heatmap.shape[0], img.shape[1] / heatmap.shape[1]))
    
    heatmap_jet = cm.get_cmap("jet")(heatmap_resized)[..., :3]
    
    img_normalized = (img - np.min(img)) / (np.max(img) - np.min(img) + 1e-8)
    img_rgb = np.stack([img_normalized, img_normalized, img_normalized], axis=-1)
    
    superimposed_img = heatmap_jet * alpha + img_rgb * (1 - alpha)
    superimposed_img = np.clip(superimposed_img, 0, 1) 
    
    return superimposed_img