

import numpy as np
import pywt

# ==========================================
# WPD CONFIGURATION
# ==========================================

WAVELET = "haar"
LEVEL = 6
SEGMENT_LENGTH = 8192
MODE = "periodization"


# ==========================================
# 1. FORWARD WPD
# ==========================================

def wpd_transform(signal):

    signal = np.asarray(signal, dtype=np.float64)

    if signal.shape != (SEGMENT_LENGTH,):
        raise ValueError(
            f"Expected signal length {SEGMENT_LENGTH}, "
            f"received {signal.shape}"
        )

    # Tạo Wavelet Packet
    wp = pywt.WaveletPacket(
        data=signal,
        wavelet=WAVELET,
        mode=MODE,
        maxlevel=LEVEL
    )

    # Lấy 64 node theo thứ tự tần số
    nodes = wp.get_level(
        LEVEL,
        order="freq"
    )

    # Xếp chồng các hệ số thành ma trận 2D
    coefficients = np.stack(
        [node.data for node in nodes],
        axis=0
    )

    paths = [node.path for node in nodes]

    if coefficients.shape != (64, 128):
        raise ValueError(
            f"Unexpected WPD shape: {coefficients.shape}"
        )

    return coefficients.astype(np.float32), paths


# ==========================================
# 2. INVERSE WPD
# ==========================================

def inverse_wpd(coefficients, paths):

    coefficients = np.asarray(
        coefficients,
        dtype=np.float64
    )

    if coefficients.shape != (64, 128):
        raise ValueError(
            f"Expected coefficient shape (64, 128), "
            f"received {coefficients.shape}"
        )

    if len(paths) != 64:
        raise ValueError("Expected 64 WPD node paths.")

    # Tạo cây WPD rỗng
    wp = pywt.WaveletPacket(
        data=None,
        wavelet=WAVELET,
        mode=MODE,
        maxlevel=LEVEL
    )

    # Gán hệ số vào đúng node
    for path, coeff in zip(paths, coefficients):
        wp[path] = coeff

    # Khôi phục tín hiệu
    reconstructed = wp.reconstruct(
        update=False
    )

    return np.asarray(
        reconstructed[:SEGMENT_LENGTH],
        dtype=np.float32
    )
