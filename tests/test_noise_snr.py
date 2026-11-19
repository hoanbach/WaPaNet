
import wfdb
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import butter, sosfiltfilt

# ==========================================
# 1. CẤU HÌNH
# ==========================================

FS = 360
SEGMENT_LENGTH = 8192

NOISE_TYPE = "bw"
TARGET_SNRS = [-10, -6, -2, 0, 2, 6, 10]

ROOT_MITDB = Path("data/mitdb")
ROOT_NSTDB = Path("data/nstdb")

OUTPUT_DIR = Path("results/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)


# ==========================================
# 2. ĐỌC ECG THAM CHIẾU
# ==========================================

ecg, ecg_fields = wfdb.rdsamp(str(ROOT_MITDB / "100"))

# Tìm đúng kênh MLII
mlii_index = ecg_fields["sig_name"].index("MLII")
clean_raw = ecg[:, mlii_index]

# Lọc Butterworth 0.67 - 100 Hz
sos = butter(
    4,
    [0.67, 100],
    btype="bandpass",
    fs=FS,
    output="sos"
)

clean_filtered = sosfiltfilt(sos, clean_raw)


# ==========================================
# 3. CẮT ECG 8192 MẪU
# ==========================================

clean_start = rng.integers(
    0,
    len(clean_filtered) - SEGMENT_LENGTH + 1
)

clean_segment = clean_filtered[
    clean_start:clean_start + SEGMENT_LENGTH
]


# ==========================================
# 4. ĐỌC VÀ CẮT NHIỄU NSTDB
# ==========================================

noise, noise_fields = wfdb.rdsamp(str(ROOT_NSTDB / NOISE_TYPE))

# Chọn ngẫu nhiên noise1 hoặc noise2
channel_index = rng.integers(0, 2)
noise_channel = noise[:, channel_index]

noise_start = rng.integers(
    0,
    len(noise_channel) - SEGMENT_LENGTH + 1
)

noise_segment = noise_channel[
    noise_start:noise_start + SEGMENT_LENGTH
]


# ==========================================
# 5. KIỂM TRA DỮ LIỆU
# ==========================================

assert len(clean_segment) == SEGMENT_LENGTH
assert len(noise_segment) == SEGMENT_LENGTH

assert np.all(np.isfinite(clean_segment))
assert np.all(np.isfinite(noise_segment))

print("===== SEGMENT INFORMATION =====")

print("Noise type:", NOISE_TYPE.upper())
print("Noise channel:", noise_fields["sig_name"][channel_index])

print("ECG length:", len(clean_segment))
print("Noise length:", len(noise_segment))

print("ECG power:", np.mean(clean_segment ** 2))
print("Noise power:", np.mean(noise_segment ** 2))


# ==========================================
# 6. TẠO NHIỄU THEO SNR MỤC TIÊU
# ==========================================

signal_power = np.mean(clean_segment ** 2)
noise_power = np.mean(noise_segment ** 2)

print("\n===== SNR EXPERIMENT =====")

for target_snr in TARGET_SNRS:

    target_ratio = 10 ** (target_snr / 10)

    # Hệ số điều chỉnh biên độ nhiễu
    a = np.sqrt(
        signal_power / (noise_power * target_ratio)
    )

    scaled_noise = a * noise_segment
    noisy_ecg = clean_segment + scaled_noise

    # Tính SNR thực tế
    actual_snr = 10 * np.log10(
        np.mean(clean_segment ** 2)
        / np.mean(scaled_noise ** 2)
    )

    print(
        f"Target: {target_snr:>3} dB | "
        f"a = {a:.6f} | "
        f"Actual: {actual_snr:.4f} dB"
    )

    # Chỉ vẽ biểu đồ tại SNR = 0 dB
    if target_snr == 0:

        time_axis = np.arange(len(clean_segment)) / FS

        fig, axes = plt.subplots(
            3, 1,
            figsize=(14, 9),
            sharex=True
        )

        # 1. ECG sạch
        axes[0].plot(time_axis, clean_segment)
        axes[0].set_title("Clean ECG")
        axes[0].set_ylabel("Amplitude (mV)")
        axes[0].grid(True)

        # 2. Nhiễu đã điều chỉnh biên độ
        axes[1].plot(time_axis, scaled_noise)
        axes[1].set_title("Scaled Baseline Wander Noise")
        axes[1].set_ylabel("Amplitude (mV)")
        axes[1].grid(True)

        # 3. ECG sau khi thêm nhiễu
        axes[2].plot(time_axis, noisy_ecg)
        axes[2].set_title("Noisy ECG (SNR = 0 dB)")
        axes[2].set_xlabel("Time (seconds)")
        axes[2].set_ylabel("Amplitude (mV)")
        axes[2].grid(True)

        fig.tight_layout()

        # Lưu biểu đồ
        output_path = OUTPUT_DIR / "bw_snr_0db.png"

        plt.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight"
        )

        print("\nFigure saved to:", output_path)

        plt.show()
        plt.close(fig)


print("\nFinished successfully!")
