
import numpy as np

from evaluation_dataset import WaPaEvaluationDataset
from wpd_transform import wpd_transform, inverse_wpd


# ==========================================
# 1. LOAD VALIDATION DATA
# ==========================================

dataset = WaPaEvaluationDataset(
    split="val",
    seed=2026
)

# Chọn 6 điều kiện nhiễu để kiểm tra
test_indices = [0, 6, 7, 20, 42, 48]

print("\n===== WPD TEST =====")


for index in test_indices:

    noisy, clean, condition, target_snr = dataset[index]

    noisy = noisy.numpy()[0]
    clean = clean.numpy()[0]

    # ======================================
    # 2. FORWARD WPD
    # ======================================

    noisy_wpd, paths = wpd_transform(noisy)

    clean_wpd, clean_paths = wpd_transform(clean)

    # ======================================
    # 3. CHECK SHAPE
    # ======================================

    print("\nCondition:", condition)
    print("Target SNR:", target_snr)

    print("Noisy WPD shape:", noisy_wpd.shape)
    print("Clean WPD shape:", clean_wpd.shape)

    # ======================================
    # 4. INVERSE WPD
    # ======================================

    reconstructed = inverse_wpd(
        clean_wpd,
        clean_paths
    )

    # ======================================
    # 5. RECONSTRUCTION ERROR
    # ======================================

    rmse = np.sqrt(
        np.mean(
            (clean - reconstructed) ** 2
        )
    )

    max_error = np.max(
        np.abs(clean - reconstructed)
    )

    print("Reconstruction RMSE:", rmse)
    print("Maximum error:", max_error)

    # ======================================
    # 6. ENERGY PRESERVATION
    # ======================================

    time_energy = np.sum(clean.astype(np.float64) ** 2)

    wpd_energy = np.sum(clean_wpd.astype(np.float64) ** 2)

    energy_ratio = wpd_energy / time_energy

    print("Energy ratio:", energy_ratio)


print("\n===== WPD TEST COMPLETED =====")
