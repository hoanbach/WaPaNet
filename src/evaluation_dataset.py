
from pathlib import Path
from itertools import combinations

import numpy as np
import wfdb
import torch
from torch.utils.data import Dataset


class WaPaEvaluationDataset(Dataset):

    def __init__(self, split="val", seed=2026):

        if split not in ["val", "test"]:
            raise ValueError("split must be 'val' or 'test'")

        self.segment_length = 8192
        self.seed = seed
        self.snr_levels = [-10, -6, -2, 0, 2, 6, 10]

        data_dir = Path("data")
        clean_path = data_dir / "processed" / "mitdb_clean_split.npz"
        noise_dir = data_dir / "nstdb"

        # ==================================
        # 1. LOAD CLEAN ECG
        # ==================================

        data = np.load(clean_path)

        all_clean = data["clean_segments"]
        all_record_ids = data["record_ids"].astype(str)

        split_records = data[f"{split}_records"].astype(str)

        mask = np.isin(all_record_ids, split_records)

        self.clean_segments = all_clean[mask].astype(
            np.float32,
            copy=False
        )

        self.record_ids = all_record_ids[mask]

        # ==================================
        # 2. LOAD NOISE RECORDS
        # ==================================

        self.noise_records = {}

        for noise_type in ["bw", "em", "ma"]:

            record = wfdb.rdrecord(
                str(noise_dir / noise_type)
            )

            self.noise_records[noise_type] = (
                record.p_signal.astype(np.float32)
            )

        # ==================================
        # 3. DEFINE 49 CONDITIONS
        # ==================================

        noise_types = ["bw", "em", "ma"]

        self.noise_combinations = []

        for number in [1, 2, 3]:

            self.noise_combinations.extend(
                combinations(noise_types, number)
            )

        self.conditions = [
            (combo, snr)
            for combo in self.noise_combinations
            for snr in self.snr_levels
        ]

        self.n_conditions = len(self.conditions)

        print(f"\nSplit: {split}")
        print("Clean segments:", self.clean_segments.shape)
        print("Unique records:", len(np.unique(self.record_ids)))
        print("Noise conditions:", self.n_conditions)
        print("Total evaluation samples:", len(self))

    # ==================================
    # 4. DATASET LENGTH
    # ==================================

    def __len__(self):

        return len(self.clean_segments) * self.n_conditions

    # ==================================
    # 5. GET DETERMINISTIC NOISE
    # ==================================

    def get_noise_segment(self, noise_type, rng):

        noise = self.noise_records[noise_type]

        channel = rng.integers(0, noise.shape[1])

        max_start = noise.shape[0] - self.segment_length

        start = rng.integers(0, max_start + 1)

        return noise[
            start:start + self.segment_length,
            channel
        ].copy()

    # ==================================
    # 6. CREATE NOISY ECG
    # ==================================

    def create_noisy_signal(
        self,
        clean,
        combo,
        target_snr,
        rng
    ):

        total_noise = np.zeros(
            self.segment_length,
            dtype=np.float32
        )

        for noise_type in combo:

            noise_segment = self.get_noise_segment(
                noise_type,
                rng
            )

            total_noise += noise_segment

        signal_power = np.mean(
            clean.astype(np.float64) ** 2
        )

        noise_power = np.mean(
            total_noise.astype(np.float64) ** 2
        )

        if noise_power < 1e-12:
            raise ValueError("Noise power is too small.")

        target_noise_power = (
            signal_power / (10 ** (target_snr / 10))
        )

        scale = np.sqrt(
            target_noise_power / noise_power
        )

        noisy = clean + total_noise * scale

        return noisy.astype(np.float32)

    # ==================================
    # 7. GET ONE EVALUATION SAMPLE
    # ==================================

    def __getitem__(self, index):

        if index < 0 or index >= len(self):
            raise IndexError("Dataset index out of range")

        # Mỗi đoạn ECG có đủ 49 điều kiện
        clean_index = index // self.n_conditions
        condition_index = index % self.n_conditions

        clean = self.clean_segments[clean_index].copy()

        combo, target_snr = self.conditions[condition_index]

        # Seed riêng cho từng cặp ECG và điều kiện
        rng = np.random.default_rng(
            np.random.SeedSequence([
                self.seed,
                clean_index,
                condition_index
            ])
        )

        noisy = self.create_noisy_signal(
            clean,
            combo,
            target_snr,
            rng
        )

        noisy_tensor = torch.from_numpy(
            noisy[np.newaxis, :]
        )

        clean_tensor = torch.from_numpy(
            clean[np.newaxis, :]
        )

        condition_name = "+".join(combo)

        return (
            noisy_tensor,
            clean_tensor,
            condition_name,
            float(target_snr)
        )
