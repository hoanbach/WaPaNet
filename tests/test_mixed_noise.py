
from pathlib import Path
import numpy as np
import wfdb
from itertools import combinations

# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 42
SEGMENT_LENGTH = 8192

SNR_LEVELS = [-10, -6, -2, 0, 2, 6, 10]

DATA_DIR = Path("data/nstdb")
CLEAN_DATA_PATH = Path("data/processed/mitdb_clean_split.npz")

rng = np.random.default_rng(SEED)

# ==========================================
# 2. LOAD CLEAN ECG
# ==========================================

data = np.load(CLEAN_DATA_PATH)

clean_segments = data["clean_segments"]

# Lấy một đoạn ECG sạch để kiểm tra
clean_signal = clean_segments[0].astype(np.float32)

print("Clean ECG shape:", clean_segments.shape)
print("Selected segment:", clean_signal.shape)

# ==========================================
# 3. LOAD NOISE RECORDS
# ==========================================

noise_records = {}

for noise_type in ["bw", "em", "ma"]:

    record_path = DATA_DIR / noise_type

    record = wfdb.rdrecord(str(record_path))

    noise_records[noise_type] = record.p_signal.astype(np.float32)

    print(
        f"{noise_type}: "
        f"shape={noise_records[noise_type].shape}"
    )

# ==========================================
# 4. EXTRACT RANDOM NOISE SEGMENT
# ==========================================

def get_noise_segment(noise_type):

    noise = noise_records[noise_type]

    # Chọn ngẫu nhiên một trong hai kênh
    channel = rng.integers(0, noise.shape[1])

    # Chọn vị trí bắt đầu ngẫu nhiên
    max_start = noise.shape[0] - SEGMENT_LENGTH

    start = rng.integers(0, max_start + 1)

    noise_segment = noise[
        start:start + SEGMENT_LENGTH,
        channel
    ].copy()

    return noise_segment


# ==========================================
# 5. MIX NOISE AND CONTROL SNR
# ==========================================

def create_noisy_signal(clean, noise_types, target_snr):

    # Tổng hợp các thành phần nhiễu
    total_noise = np.zeros_like(clean, dtype=np.float32)

    for noise_type in noise_types:

        noise_segment = get_noise_segment(noise_type)

        total_noise += noise_segment

    # Công suất tín hiệu sạch
    signal_power = np.mean(clean ** 2)

    # Công suất nhiễu tổng trước khi điều chỉnh
    noise_power = np.mean(total_noise ** 2)

    if noise_power < 1e-12:
        raise ValueError("Noise power is too small.")

    # Công suất nhiễu cần có theo SNR mục tiêu
    target_noise_power = (
        signal_power / (10 ** (target_snr / 10))
    )

    # Hệ số điều chỉnh biên độ nhiễu
    scale = np.sqrt(target_noise_power / noise_power)

    # Tạo tín hiệu nhiễu
    scaled_noise = total_noise * scale

    noisy_signal = clean + scaled_noise

    # Kiểm tra SNR thực tế
    actual_snr = 10 * np.log10(
        np.mean(clean ** 2) /
        np.mean(scaled_noise ** 2)
    )

    return noisy_signal, actual_snr


# ==========================================
# 6. DEFINE 7 NOISE COMBINATIONS
# ==========================================

noise_types = ["bw", "em", "ma"]

noise_combinations = []

# Nhiễu đơn, kép và ba
for number_of_types in [1, 2, 3]:

    noise_combinations.extend(
        combinations(noise_types, number_of_types)
    )

print("\nNoise combinations:")

for combo in noise_combinations:
    print(" + ".join(combo))


# ==========================================
# 7. TEST ALL COMBINATIONS AND SNR LEVELS
# ==========================================

print("\n===== SNR VERIFICATION =====")

max_error = 0.0

for combo in noise_combinations:

    print(f"\nNoise: {' + '.join(combo)}")

    for target_snr in SNR_LEVELS:

        noisy_signal, actual_snr = create_noisy_signal(
            clean_signal,
            combo,
            target_snr
        )

        error = abs(actual_snr - target_snr)

        max_error = max(max_error, error)

        print(
            f"Target SNR: {target_snr:>3} dB | "
            f"Actual SNR: {actual_snr:>7.3f} dB | "
            f"Error: {error:.6f} dB"
        )


# ==========================================
# 8. FINAL RESULT
# ==========================================

print("\n===== TEST COMPLETED =====")
print("Number of noise combinations:", len(noise_combinations))
print("Number of SNR levels:", len(SNR_LEVELS))
print("Total test cases:", len(noise_combinations) * len(SNR_LEVELS))
print("Maximum SNR error:", max_error, "dB")
