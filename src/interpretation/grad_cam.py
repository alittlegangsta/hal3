# src/interpretation/grad_cam.py (已回退到“单一输入”模型)

import tensorflow as tf
import numpy as np
import matplotlib.cm as cm
from scipy.ndimage import zoom

# --- [核心修正]: 回退到单一输入版本 ---
def make_gradcam_heatmap(img_array, model, last_conv_layer_name):
    """
    为给定的(单一输入)图像和模型生成Grad-CAM热力图。
    """
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        class_channel = preds[0]

    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()
# --- [修正结束] ---

def superimpose_gradcam(img, heatmap, alpha=0.5):
    """
    将热力图平滑放大并叠加到原始尺度图上。
    """
    heatmap_resized = zoom(heatmap, (img.shape[0] / heatmap.shape[0], img.shape[1] / heatmap.shape[1]))
    
    heatmap_jet = cm.get_cmap("jet")(heatmap_resized)[..., :3]
    
    img_normalized = (img - np.min(img)) / (np.max(img) - np.min(img) + 1e-8)
    img_rgb = np.stack([img_normalized, img_normalized, img_normalized], axis=-1)
    
    superimposed_img = heatmap_jet * alpha + img_rgb * (1 - alpha)
    superimposed_img = np.clip(superimposed_img, 0, 1) 
    
    return superimposed_img