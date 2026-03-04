import io
import numpy as np
from PIL import Image

def _ela_single_channel(pil_img: Image.Image, quality: int) -> np.ndarray:
    pil_img = pil_img.convert("RGB")

    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    compressed = Image.open(buf).convert("RGB")

    orig = np.asarray(pil_img).astype(np.float32)
    comp = np.asarray(compressed).astype(np.float32)
    diff = np.abs(orig - comp)

    ela = diff.mean(axis=-1)  # (H,W)
    mx = float(ela.max()) if ela.max() > 0 else 1.0
    ela = (ela / mx) * 255.0
    return ela.astype(np.uint8)

def ela_3ch_q70_80_90(pil_img: Image.Image) -> np.ndarray:
    c70 = _ela_single_channel(pil_img, 70)
    c80 = _ela_single_channel(pil_img, 80)
    c90 = _ela_single_channel(pil_img, 90)
    return np.stack([c70, c80, c90], axis=-1)
