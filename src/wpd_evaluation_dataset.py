
from pathlib import Path
import hashlib

import numpy as np
import torch
from torch.utils.data import Dataset

from .evaluation_dataset import WaPaEvaluationDataset
from .wpd_transform import (
    wpd_transform,
    WAVELET,
    LEVEL,
    SEGMENT_LENGTH,
    MODE,
)


class WaPaWPDEvaluationDataset(Dataset):

    CACHE_VERSION = 1

    def __init__(self, split="val", seed=2026):

        self.base_dataset = WaPaEvaluationDataset(
            split=split,
            seed=seed
        )

        self.split = split
        self.seed = seed
        self.n_conditions = self.base_dataset.n_conditions

        # Kích thước ma trận WPD
        num_bands = 2 ** LEVEL
        coeff_per_band = SEGMENT_LENGTH // num_bands

        self.coeff_shape = (
            num_bands,
            coeff_per_band
        )

        self.paths = None
        self.cache_ready = False
        self.pending_writes = 0

        # Số đoạn ECG sạch và số mẫu đánh giá
        self.n_clean = len(self.base_dataset.clean_segments)
        self.n_samples = len(self.base_dataset)

        # Thư mục cache
        self.cache_dir = Path(
            "data/processed/wpd_cache"
        )

        # Tạo mã nhận diện dữ liệu nguồn
        self.cache_tag = self._make_cache_tag()

        # Đường dẫn cache
        self.noisy_cache_path = (
            self.cache_dir /
            f"{self.cache_tag}_noisy.npy"
        )

        self.clean_cache_path = (
            self.cache_dir /
            f"{self.cache_tag}_clean.npy"
        )

        self.noisy_valid_path = (
            self.cache_dir /
            f"{self.cache_tag}_noisy_valid.npy"
        )

        self.clean_valid_path = (
            self.cache_dir /
            f"{self.cache_tag}_clean_valid.npy"
        )

        # Chưa tạo file cache ngay tại đây.
        # Cache chỉ được mở khi thực sự truy cập mẫu.
        # Nhờ vậy, dataset test không tạo file nếu chưa đánh giá.

        noisy_size = (
            self.n_samples
            * np.prod(self.coeff_shape)
            * np.dtype(np.float32).itemsize
        )

        clean_size = (
            self.n_clean
            * np.prod(self.coeff_shape)
            * np.dtype(np.float32).itemsize
        )

        print(
            f"[WPD cache] Split: {split}"
        )

        print(
            f"[WPD cache] Noisy cache: "
            f"{noisy_size / (1024 ** 3):.2f} GiB"
        )

        print(
            f"[WPD cache] Clean cache: "
            f"{clean_size / (1024 ** 2):.2f} MiB"
        )

    def _make_cache_tag(self):

        # Cache phụ thuộc dữ liệu ECG và dữ liệu nhiễu
        source_files = [
            Path("data/processed/mitdb_clean_split.npz")
        ]

        for noise_type in ["bw", "em", "ma"]:

            source_files.append(
                Path("data/nstdb") / f"{noise_type}.hea"
            )

            source_files.append(
                Path("data/nstdb") / f"{noise_type}.dat"
            )

        signatures = []

        for path in source_files:

            if not path.exists():
                raise FileNotFoundError(
                    f"Không tìm thấy dữ liệu nguồn: {path}"
                )

            stat = path.stat()

            signatures.append(
                f"{path.name}_{stat.st_size}_{stat.st_mtime_ns}"
            )

        source_string = "|".join(signatures)

        source_hash = hashlib.sha1(
            source_string.encode("utf-8")
        ).hexdigest()[:12]

        return (
            f"v{self.CACHE_VERSION}_"
            f"{self.split}_seed{self.seed}_"
            f"{WAVELET}_L{LEVEL}_{MODE}_"
            f"N{SEGMENT_LENGTH}_{source_hash}"
        )

    @staticmethod
    def _open_memmap(path, shape, dtype):

        created = False

        if path.exists():

            try:

                array = np.load(
                    path,
                    mmap_mode="r+"
                )

                if (
                    array.shape == shape
                    and array.dtype == np.dtype(dtype)
                ):
                    return array, created

            except (OSError, ValueError, EOFError):
                pass

            # File cache không hợp lệ
            path.unlink(missing_ok=True)

        array = np.lib.format.open_memmap(
            path,
            mode="w+",
            dtype=dtype,
            shape=shape
        )

        created = True

        return array, created

    def _ensure_cache_open(self):

        if self.cache_ready:
            return

        self.cache_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        # ==================================
        # 1. NOISY WPD CACHE
        # ==================================

        noisy_shape = (
            self.n_samples,
            *self.coeff_shape
        )

        self.noisy_cache, noisy_created = (
            self._open_memmap(
                self.noisy_cache_path,
                noisy_shape,
                np.float32
            )
        )

        self.noisy_valid, noisy_valid_created = (
            self._open_memmap(
                self.noisy_valid_path,
                (self.n_samples,),
                np.bool_
            )
        )

        if noisy_created or noisy_valid_created:

            self.noisy_valid[:] = False
            self.noisy_valid.flush()

        # ==================================
        # 2. CLEAN WPD CACHE
        # ==================================

        clean_shape = (
            self.n_clean,
            *self.coeff_shape
        )

        self.clean_cache, clean_created = (
            self._open_memmap(
                self.clean_cache_path,
                clean_shape,
                np.float32
            )
        )

        self.clean_valid, clean_valid_created = (
            self._open_memmap(
                self.clean_valid_path,
                (self.n_clean,),
                np.bool_
            )
        )

        if clean_created or clean_valid_created:

            self.clean_valid[:] = False
            self.clean_valid.flush()

        self.cache_ready = True

        print(
            f"[WPD cache] Noisy available: "
            f"{int(self.noisy_valid.sum())}/{self.n_samples}"
        )

        print(
            f"[WPD cache] Clean available: "
            f"{int(self.clean_valid.sum())}/{self.n_clean}"
        )

        print(
            f"[WPD cache] Location: {self.cache_dir}"
        )

    def __len__(self):

        return self.n_samples

    def _check_paths(self, paths):

        if self.paths is None:

            self.paths = paths

        elif self.paths != paths:

            raise RuntimeError(
                "WPD paths không nhất quán!"
            )

    def flush_cache(self):

        if not self.cache_ready:
            return

        # Ghi dữ liệu hệ số trước
        self.noisy_cache.flush()
        self.clean_cache.flush()

        # Sau đó ghi trạng thái cache
        self.noisy_valid.flush()
        self.clean_valid.flush()

        self.pending_writes = 0

    def __getitem__(self, index):

        if index < 0 or index >= self.n_samples:
            raise IndexError(
                "Dataset index out of range"
            )

        self._ensure_cache_open()

        # Xác định ECG sạch và điều kiện nhiễu
        clean_index = index // self.n_conditions
        condition_index = index % self.n_conditions

        combo, target_snr = (
            self.base_dataset.conditions[condition_index]
        )

        condition_name = "+".join(combo)

        noisy_paths = None

        # ==================================
        # 1. NOISY WPD
        # ==================================

        if not self.noisy_valid[index]:

            # Tạo ECG nhiễu theo đúng cơ chế hiện tại
            noisy, clean, _, _ = (
                self.base_dataset[index]
            )

            noisy = noisy.squeeze(0).numpy()

            noisy_coeff, noisy_paths = wpd_transform(
                noisy
            )

            self._check_paths(noisy_paths)

            self.noisy_cache[index] = noisy_coeff
            self.noisy_valid[index] = True

            self.pending_writes += 1

        # ==================================
        # 2. CLEAN WPD
        # ==================================

        if not self.clean_valid[clean_index]:

            # Nếu vừa tạo noisy ở trên thì đã có clean
            if not self.noisy_valid[index]:
                raise RuntimeError(
                    "Không lấy được ECG sạch!"
                )

            # Lấy ECG sạch trực tiếp từ dataset gốc
            clean = self.base_dataset.clean_segments[
                clean_index
            ]

            clean_coeff, clean_paths = wpd_transform(
                clean
            )

            self._check_paths(clean_paths)

            if (
                noisy_paths is not None
                and noisy_paths != clean_paths
            ):
                raise RuntimeError(
                    "WPD paths của noisy và clean không khớp!"
                )

            self.clean_cache[clean_index] = clean_coeff
            self.clean_valid[clean_index] = True

            self.pending_writes += 1

        # ==================================
        # 3. PERIODIC CACHE FLUSH
        # ==================================

        if self.pending_writes >= 64:
            self.flush_cache()

        # ==================================
        # 4. READ CACHED COEFFICIENTS
        # ==================================

        noisy_coeff = np.array(
            self.noisy_cache[index],
            dtype=np.float32,
            copy=True
        )

        clean_coeff = np.array(
            self.clean_cache[clean_index],
            dtype=np.float32,
            copy=True
        )

        noisy_tensor = torch.from_numpy(
            noisy_coeff[np.newaxis, :, :]
        )

        clean_tensor = torch.from_numpy(
            clean_coeff[np.newaxis, :, :]
        )

        return (
            noisy_tensor,
            clean_tensor,
            condition_name,
            float(target_snr)
        )
