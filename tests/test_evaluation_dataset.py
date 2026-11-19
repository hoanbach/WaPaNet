
import numpy as np

from evaluation_dataset import WaPaEvaluationDataset


def calculate_snr(noisy, clean):

    noise = noisy - clean

    signal_power = np.mean(
        clean.astype(np.float64) ** 2
    )

    noise_power = np.mean(
        noise.astype(np.float64) ** 2
    )

    return 10 * np.log10(signal_power / noise_power)


for split in ["val", "test"]:

    print("\n==============================")
    print("TEST SPLIT:", split)
    print("==============================")

    dataset = WaPaEvaluationDataset(
        split=split,
        seed=2026
    )

    # Kiểm tra số lượng mẫu
    print("Dataset length:", len(dataset))

    # Lấy mẫu đầu tiên
    noisy_1, clean_1, condition_1, snr_1 = dataset[0]

    # Lấy lại đúng mẫu đó
    noisy_2, clean_2, condition_2, snr_2 = dataset[0]

    # Kiểm tra tính cố định
    print(
        "Same noisy signal:",
        np.array_equal(
            noisy_1.numpy(),
            noisy_2.numpy()
        )
    )

    print(
        "Same clean signal:",
        np.array_equal(
            clean_1.numpy(),
            clean_2.numpy()
        )
    )

    print("Condition:", condition_1)
    print("Target SNR:", snr_1)

    actual_snr = calculate_snr(
        noisy_1.numpy()[0],
        clean_1.numpy()[0]
    )

    print("Actual SNR:", actual_snr)

    # Kiểm tra một số điều kiện khác nhau
    print("\nChecking selected conditions:")

    for condition_index in [0, 6, 7, 20, 42, 48]:

        noisy, clean, condition, target_snr = dataset[
            condition_index
        ]

        actual_snr = calculate_snr(
            noisy.numpy()[0],
            clean.numpy()[0]
        )

        print(
            f"{condition:12s} | "
            f"Target: {target_snr:>5.1f} dB | "
            f"Actual: {actual_snr:>7.3f} dB"
        )

    print("\n===== SPLIT TEST COMPLETED =====")
