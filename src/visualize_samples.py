
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from src.wapanet import WaPaNet
from src.evaluation_dataset import WaPaEvaluationDataset
from src.wpd_transform import wpd_transform, inverse_wpd


# =====================================================
# 1. CONFIGURATION
# =====================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FS = 360
SEED = 2026

CHECKPOINT_PATH = Path("checkpoints/wapanet_best.pth")
OUTPUT_DIR = Path("results/visualizations")

# Ba mẫu ECG tương ứng với ba loại nhiễu riêng biệt
SAMPLES = {
    0: "bw",
    7: "em",
    14: "ma"
}

# Khoảng thời gian phóng to
ZOOM_START = 5.0
ZOOM_END = 7.0


# =====================================================
# 2. LOAD MODEL
# =====================================================

def load_model():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint: {CHECKPOINT_PATH}"
        )

    model = WaPaNet(num_blocks=3).to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"Đã tải mô hình trên: {DEVICE}")

    return model


# =====================================================
# 3. CONVERT DATA TO NUMPY
# =====================================================

def to_numpy(data):

    if isinstance(data, torch.Tensor):
        return data.detach().cpu().numpy()

    return np.asarray(data)


# =====================================================
# 4. DENOISE ONE ECG SAMPLE
# =====================================================

def denoise_sample(model, noisy_time):

    # Chuyển ECG sang miền Wavelet Packet
    noisy_coeff, paths = wpd_transform(noisy_time)

    input_tensor = torch.from_numpy(
        noisy_coeff
    ).float().unsqueeze(0).unsqueeze(0).to(DEVICE)

    # Dự đoán bằng WaPa-Net
    with torch.inference_mode():
        output_tensor = model(input_tensor)

    denoised_coeff = (
        output_tensor.squeeze(0)
        .squeeze(0)
        .cpu()
        .numpy()
    )

    # Khôi phục về miền thời gian
    denoised_time = inverse_wpd(
        denoised_coeff,
        paths
    )

    return denoised_time


# =====================================================
# 5. LOAD THREE ECG SAMPLES
# =====================================================

def load_samples(model, dataset):

    samples = []

    for sample_index, expected_condition in SAMPLES.items():

        print(f"\nĐang xử lý sample {sample_index}...")

        if sample_index >= len(dataset):
            raise IndexError(
                f"Sample {sample_index} vượt quá kích thước dataset."
            )

        noisy_time, clean_time, condition, target_snr = (
            dataset[sample_index]
        )

        noisy_time = to_numpy(noisy_time).reshape(-1)
        clean_time = to_numpy(clean_time).reshape(-1)

        # Kiểm tra loại nhiễu để tránh gắn nhãn sai
        actual_condition = str(condition).lower().strip()

        if actual_condition != expected_condition:
            raise ValueError(
                f"Sample {sample_index}: "
                f"mong đợi {expected_condition}, "
                f"nhưng dataset trả về {actual_condition}."
            )

        # Khử nhiễu
        denoised_time = denoise_sample(
            model,
            noisy_time
        )

        samples.append({
            "sample_index": sample_index,
            "condition": actual_condition.upper(),
            "target_snr": float(target_snr),
            "clean": clean_time,
            "noisy": noisy_time,
            "denoised": denoised_time
        })

    return samples


# =====================================================
# 6. PLOT THREE NOISE TYPES IN ONE FIGURE
# =====================================================

def plot_comparison(samples):

    fig, axes = plt.subplots(
        3, 2,
        figsize=(18, 12)
    )

    fig.suptitle(
        "WaPa-Net ECG Denoising Comparison",
        fontsize=17,
        fontweight="bold"
    )

    for row, sample in enumerate(samples):

        clean_time = sample["clean"]
        noisy_time = sample["noisy"]
        denoised_time = sample["denoised"]

        sample_index = sample["sample_index"]
        condition = sample["condition"]
        target_snr = sample["target_snr"]

        time_axis = np.arange(len(clean_time)) / FS

        # Hai biểu đồ của cùng một loại nhiễu
        ax_full = axes[row, 0]
        ax_zoom = axes[row, 1]

        # -----------------------------------------
        # CỘT 1: FULL SIGNAL
        # -----------------------------------------

        ax_full.plot(
            time_axis,
            clean_time,
            label="Clean ECG",
            linewidth=1
        )

        ax_full.plot(
            time_axis,
            noisy_time,
            label="Noisy ECG",
            alpha=0.65,
            linewidth=0.8
        )

        ax_full.plot(
            time_axis,
            denoised_time,
            label="Denoised ECG (WaPa-Net)",
            linewidth=1
        )

        ax_full.set_title(
            f"{condition} | Full Signal | "
            f"Sample {sample_index} | SNR {target_snr:.0f} dB"
        )

        ax_full.set_xlabel("Time (s)")
        ax_full.set_ylabel("Amplitude (mV)")
        ax_full.grid(True, alpha=0.3)
        ax_full.legend(fontsize=8)

        # -----------------------------------------
        # CỘT 2: ZOOMED SIGNAL
        # -----------------------------------------

        zoom_mask = (
            (time_axis >= ZOOM_START)
            & (time_axis <= ZOOM_END)
        )

        ax_zoom.plot(
            time_axis[zoom_mask],
            clean_time[zoom_mask],
            label="Clean ECG",
            linewidth=1.5
        )

        ax_zoom.plot(
            time_axis[zoom_mask],
            noisy_time[zoom_mask],
            label="Noisy ECG",
            alpha=0.65,
            linewidth=1
        )

        ax_zoom.plot(
            time_axis[zoom_mask],
            denoised_time[zoom_mask],
            label="Denoised ECG (WaPa-Net)",
            linewidth=1.2
        )

        ax_zoom.set_title(
            f"{condition} | Zoomed Signal "
            f"({ZOOM_START}-{ZOOM_END} s)"
        )

        ax_zoom.set_xlabel("Time (s)")
        ax_zoom.set_ylabel("Amplitude (mV)")
        ax_zoom.grid(True, alpha=0.3)
        ax_zoom.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    # Lưu một hình duy nhất
    output_path = OUTPUT_DIR / "comparison_bw_em_ma.png"

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"\nĐã lưu hình: {output_path}")

    plt.show()
    plt.close(fig)


# =====================================================
# 7. MAIN
# =====================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Đang tải mô hình...")
    model = load_model()

    print("\nĐang tải test dataset...")

    dataset = WaPaEvaluationDataset(
        split="test",
        seed=SEED
    )

    print(f"Số lượng mẫu test: {len(dataset)}")

    # Tải và xử lý ba mẫu
    samples = load_samples(model, dataset)

    # Vẽ chung thành một hình
    plot_comparison(samples)

    print("\nHoàn thành trực quan hóa ECG!")


if __name__ == "__main__":
    main()
