
from pathlib import Path
from itertools import combinations

import numpy as np
import wfdb
import torch
from torch.utils.data import Dataset


class WaPaNoisyDataset(Dataset):

    def __init__(
        self,
        split="train",
        seed=42
    ):

        # ==================================
        # 1. CONFIGURATION
        # ==================================

        self.segment_length = 8192
        self.snr_levels = [-10, -6, -2, 0, 2, 6, 10]

        # Random generator riêng của Dataset
        self.rng = np.random.default_rng(seed)

        data_dir = Path("data")

        clean_path = (
            data_dir / "processed" / "mitdb_clean_split.npz"
        )

        noise_dir = data_dir / "nstdb"

        if split not in ["train", "val", "test"]:
            raise ValueError(
                f"Invalid split: {split}"
            )

        if not clean_path.exists():
            raise FileNotFoundError(
                f"Clean dataset not found: {clean_path}"
            )

        # ==================================
        # 2. LOAD CLEAN ECG
        # ==================================

        with np.load(clean_path) as data:

            required_keys = [
                "clean_segments",
                "record_ids",
                f"{split}_records"
            ]

            for key in required_keys:
                if key not in data:
                    raise KeyError(
                        f"Missing key '{key}' in {clean_path}"
                    )

            all_clean = data["clean_segments"]

            all_record_ids = data["record_ids"].astype(str)

            split_records = data[f"{split}_records"].astype(str)

        # Kiểm tra kích thước ECG
        if all_clean.ndim != 2:
            raise ValueError(
                "clean_segments must have shape (N, 8192). "
                f"Received: {all_clean.shape}"
            )

        if all_clean.shape[1] != self.segment_length:
            raise ValueError(
                f"Expected segment length {self.segment_length}, "
                f"received {all_clean.shape[1]}"
            )

        if len(all_record_ids) != len(all_clean):
            raise ValueError(
                "record_ids and clean_segments have different lengths."
            )

        if not np.isfinite(all_clean).all():
            raise ValueError(
                "Clean ECG contains NaN or Inf values."
            )

        # Chỉ lấy các đoạn thuộc tập được chọn
        mask = np.isin(all_record_ids, split_records)

        self.clean_segments = all_clean[mask].astype(
            np.float32,
            copy=True
        )

        self.record_ids = all_record_ids[mask]

        if len(self.clean_segments) == 0:
            raise ValueError(
                f"No clean ECG segments found for split '{split}'."
            )

        print(f"\nSplit: {split}")
        print("Clean segments:", self.clean_segments.shape)
        print("Unique records:", len(np.unique(self.record_ids)))

        # ==================================
        # 3. LOAD NSTDB NOISE
        # ==================================

        self.noise_records = {}

        for noise_type in ["bw", "em", "ma"]:

            noise_path = noise_dir / noise_type

            if not Path(str(noise_path) + ".hea").exists():
                raise FileNotFoundError(
                    f"Noise record not found: {noise_path}"
                )

            record = wfdb.rdrecord(
                str(noise_path)
            )

            noise_signal = record.p_signal

            if noise_signal is None:
                raise ValueError(
                    f"Noise record '{noise_type}' has no signal data."
                )

            noise_signal = np.asarray(
                noise_signal,
                dtype=np.float32
            )

            if noise_signal.ndim != 2:
                raise ValueError(
                    f"Noise '{noise_type}' must have shape "
                    f"(samples, channels). "
                    f"Received: {noise_signal.shape}"
                )

            if noise_signal.shape[0] < self.segment_length:
                raise ValueError(
                    f"Noise '{noise_type}' is shorter than "
                    f"{self.segment_length} samples."
                )

            if noise_signal.shape[1] < 1:
                raise ValueError(
                    f"Noise '{noise_type}' has no channels."
                )

            if not np.isfinite(noise_signal).all():
                raise ValueError(
                    f"Noise '{noise_type}' contains NaN or Inf."
                )

            self.noise_records[noise_type] = noise_signal

            print(
                f"Noise {noise_type}: {noise_signal.shape}"
            )

        # ==================================
        # 4. DEFINE NOISE COMBINATIONS
        # ==================================

        noise_types = ["bw", "em", "ma"]

        self.noise_combinations = []

        for number in [1, 2, 3]:

            self.noise_combinations.extend(
                combinations(noise_types, number)
            )

        # Tạo 49 điều kiện nhiễu
        self.conditions = [
            (combo, snr)
            for combo in self.noise_combinations
            for snr in self.snr_levels
        ]

        print(
            "Noise combinations:",
            len(self.noise_combinations)
        )

        print(
            "Total conditions:",
            len(self.conditions)
        )

    # ==================================
    # 5. DATASET LENGTH
    # ==================================

    def __len__(self):

        return len(self.clean_segments)

    # ==================================
    # 6. EXTRACT RANDOM NOISE
    # ==================================

    def get_noise_segment(self, noise_type):

        noise = self.noise_records[noise_type]

        channel = self.rng.integers(
            0,
            noise.shape[1]
        )

        max_start = (
            noise.shape[0] - self.segment_length
        )

        start = self.rng.integers(
            0,
            max_start + 1
        )

        segment = noise[
            start:start + self.segment_length,
            channel
        ]

        return segment.copy()

    # ==================================
    # 7. GENERATE NOISY ECG
    # ==================================

    def create_noisy_signal(self, clean, combo, target_snr):

        total_noise = np.zeros_like(
            clean,
            dtype=np.float32
        )

        for noise_type in combo:

            noise_segment = self.get_noise_segment(
                noise_type
            )

            total_noise += noise_segment

        # Công suất ECG sạch
        signal_power = np.mean(
            clean.astype(np.float64) ** 2
        )

        # Công suất nhiễu tổng hợp
        noise_power = np.mean(
            total_noise.astype(np.float64) ** 2
        )

        if not np.isfinite(signal_power) or signal_power <= 0:
            raise ValueError(
                "Invalid clean ECG signal power."
            )

        if not np.isfinite(noise_power) or noise_power < 1e-12:
            raise ValueError(
                "Noise power is too small or invalid."
            )

        # Công suất nhiễu mục tiêu theo SNR
        target_noise_power = (
            signal_power / (10 ** (target_snr / 10))
        )

        # Hệ số điều chỉnh biên độ nhiễu
        scale = np.sqrt(
            target_noise_power / noise_power
        )

        noisy = clean + total_noise * scale

        if not np.isfinite(noisy).all():
            raise ValueError(
                "Generated noisy ECG contains NaN or Inf."
            )

        return noisy.astype(np.float32)

    # ==================================
    # 8. GET ONE SAMPLE
    # ==================================

    def __getitem__(self, index):

        clean = self.clean_segments[index].copy()

        # Chọn ngẫu nhiên một trong 49 điều kiện
        condition_index = self.rng.integers(
            0,
            len(self.conditions)
        )

        combo, target_snr = self.conditions[
            condition_index
        ]

        noisy = self.create_noisy_signal(
            clean,
            combo,
            target_snr
        )

        # Thêm chiều channel cho Conv1D
        noisy_tensor = torch.from_numpy(
            noisy[np.newaxis, :]
        )

        clean_tensor = torch.from_numpy(
            clean[np.newaxis, :]
        )

        return noisy_tensor, clean_tensor
