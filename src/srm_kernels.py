import numpy as np

def get_srm30_kernels() -> np.ndarray:
    """
    Returns a fixed bank of 30 SRM-like high-pass residual kernels.
    Shape: (30, 5, 5), dtype float32

    This implementation guarantees exactly 30 kernels by constructing
    5 base kernels and applying 6 transforms (rotations/flips) => 5*6=30.
    """
    F = []

    # ---- 5 base residual filters (5x5) ----
    k1 = np.array([
        [0,  0,  0,  0, 0],
        [0, -1,  2, -1, 0],
        [0,  2, -4,  2, 0],
        [0, -1,  2, -1, 0],
        [0,  0,  0,  0, 0]
    ], dtype=np.float32)

    k2 = np.array([
        [0,  0,  0,  0, 0],
        [0,  0, -1,  0, 0],
        [0, -1,  4, -1, 0],
        [0,  0, -1,  0, 0],
        [0,  0,  0,  0, 0]
    ], dtype=np.float32)

    k3 = np.array([
        [0,  0,  0,  0, 0],
        [0, -1,  0,  1, 0],
        [0, -2,  0,  2, 0],
        [0, -1,  0,  1, 0],
        [0,  0,  0,  0, 0]
    ], dtype=np.float32)

    k4 = np.array([
        [0,  0,  0,  0, 0],
        [0,  1, -2,  1, 0],
        [0, -2,  4, -2, 0],
        [0,  1, -2,  1, 0],
        [0,  0,  0,  0, 0]
    ], dtype=np.float32)

    # A diagonal/edge residual variant
    k5 = np.array([
        [0,  0,  0,  0, 0],
        [0, -1,  1,  0, 0],
        [0,  1,  0, -1, 0],
        [0,  0, -1,  1, 0],
        [0,  0,  0,  0, 0]
    ], dtype=np.float32)

    bases = [k1, k2, k3, k4, k5]

    # ---- 6 transforms per base => 30 total ----
    for b in bases:
        F.append(b)
        F.append(np.rot90(b, 1))
        F.append(np.rot90(b, 2))
        F.append(np.rot90(b, 3))
        F.append(np.fliplr(b))
        F.append(np.flipud(b))

    # Guarantee exactly 30
    F = F[:30]
    K = np.stack(F, axis=0).astype(np.float32)  # (30,5,5)

    # Normalize each kernel by sum(abs) for stable scaling
    for i in range(K.shape[0]):
        s = float(np.sum(np.abs(K[i])))
        if s > 0:
            K[i] /= s

    return K