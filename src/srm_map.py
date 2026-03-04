import numpy as np
import tensorflow as tf
from PIL import Image
from .srm_kernels import get_srm30_kernels

# ---- Build TF kernels ONCE (robust to kernel size) ----
# K: (30, kh, kw)
K = get_srm30_kernels().astype(np.float32)
if K.ndim != 3 or K.shape[0] != 30:
    raise ValueError(f"Expected SRM kernels shape (30,kh,kw). Got {K.shape}")

kh, kw = int(K.shape[1]), int(K.shape[2])

# TF conv2d filter shape = (kh, kw, in_channels, out_channels)
# We want in_channels=1, out_channels=30
K_tf = tf.constant(np.transpose(K, (1, 2, 0)), dtype=tf.float32)  # (kh,kw,30)
K_tf = tf.reshape(K_tf, (kh, kw, 1, 30))  # (kh,kw,1,30)

@tf.function
def _srm30_mean_abs(gray01_bhw1: tf.Tensor) -> tf.Tensor:
    """
    gray01_bhw1: (1,H,W,1) float32 in [0,1]
    returns: (H,W) float32 in [0,1] after per-image normalization
    """
    r = tf.nn.conv2d(gray01_bhw1, K_tf, strides=1, padding="SAME")  # (1,H,W,30)
    r = tf.abs(r)
    m = tf.reduce_mean(r, axis=-1)  # (1,H,W)
    m = m[0]  # (H,W)

    mx = tf.reduce_max(m)
    m = tf.cond(mx > 0, lambda: m / mx, lambda: m)
    return m

def srm30_to_1ch_map(pil_img: Image.Image) -> np.ndarray:
    """
    FAST SRM30 1-channel residual map:
    mean(abs(residuals)) over 30 SRM filters, normalized to 0..255 uint8.
    """
    img = pil_img.convert("L")
    x = np.asarray(img).astype(np.float32) / 255.0  # (H,W)
    x = x[None, ..., None]  # (1,H,W,1)

    m = _srm30_mean_abs(tf.constant(x, dtype=tf.float32))  # (H,W) float32 0..1
    return (m.numpy() * 255.0).astype(np.uint8)