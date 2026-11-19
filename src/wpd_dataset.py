
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .noisy_dataset import WaPaNoisyDataset
from .wpd_transform import (
    wpd_transform,
    WAVELET,
    LEVEL,
    SEGMENT_LENGTH,
    MODE,
)


class WaPaWPDDataset(Dataset):

    def __init__(self, split="train", seed=42):

        # ==================================
        # 1. INITIALIZATION
        # ==================================

        self.base_dataset = WaPaNoisyDataset(
            split=split,
            seed=seed
        )

        self.paths = None

        # Những index đã ghi cache nhưng chưa xác nhận hợp lệ
        self._pending_indices = set()

        # ==================================
        # 2. WPD CONFIGURATION
        # ==================================

        num_bands = 2 ** LEVEL
        coeff_per_band = SEGMENT_LENGTH // num_bands

        self.coeff_shape = (
            num_bands,
            coeff_per_band
        )

        # ==================================
        # 3. CACHE DIRECTORY
        # ==================================

        self.cache_dir = Path(
            "data/processed/wpd_cache"
        )

        self.cache_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        dataset_path = Path(
            "data/processed/mitdb_clean_split.npz"
        )

        if not dataset_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy file: {dataset_path}"
            )

        stat = dataset_path.stat()

        cache_name = (
            f"{split}_clean_{WAVELET}_L{LEVEL}_"
            f"{MODE}_N{SEGMENT_LENGTH}_"
            f"{stat.st_mtime_ns}_{stat.st_size}"
        )

        self.cache_path = (
            self.cache_dir / f"{cache_name}.npy"
        )

        self.valid_path = (
            self.cache_dir / f"{cache_name}_valid.npy"
        )

        # ==================================
        # 4. OPEN CLEAN WPD CACHE
        # ==================================

        cache_shape = (
            len(self.base_dataset),
            *self.coeff_shape
        )

        self.clean_cache, cache_created = (
            self._open_memmap(
                self.cache_path,
                cache_shape,
                np.float32
            )
        )

        self.clean_valid, valid_created = (
            self._open_memmap(
                self.valid_path,
                (len(self.base_dataset),),
                np.bool_
            )
        )

        # Nếu một trong hai file mới được tạo,
        # toàn bộ cache phải được xem là chưa hợp lệ.
        if cache_created or valid_created:

            self.clean_valid[:] = False
            self.clean_valid.flush()

        cached_count = int(
            self.clean_valid.sum()
        )

        print(
            f"[WPD cache] {cached_count}/"
            f"{len(self.base_dataset)} clean segments available"
        )

        print(
            f"[WPD cache] Location: {self.cache_path}"
        )

    # ==================================
    # 5. OPEN OR CREATE MEMMAP
    # ==================================

    @staticmethod
    def _open_memmap(path, shape, dtype):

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
                    return array, False

                # Đóng memory map trước khi xóa file.
                # Điều này quan trọng trên Windows.
                if isinstance(array, np.memmap):
                    array._mmap.close()

                del array

            except (OSError, ValueError, EOFError):
                pass

            path.unlink(missing_ok=True)

        array = np.lib.format.open_memmap(
            path,
            mode="w+",
            dtype=dtype,
            shape=shape
        )

        return array, True

    # ==================================
    # 6. DATASET LENGTH
    # ==================================

    def __len__(self):

        return len(self.base_dataset)

    # ==================================
    # 7. FLUSH CACHE SAFELY
    # ==================================

    def flush_cache(self):

        # Bước 1: Ghi hệ số WPD xuống ổ đĩa trước
        self.clean_cache.flush()

        # Bước 2: Chỉ đánh dấu hợp lệ sau khi cache
        # hệ số đã được flush.
        if self._pending_indices:

            indices = list(
                self._pending_indices
            )

            self.clean_valid[indices] = True

            # Bước 3: Ghi trạng thái hợp lệ xuống ổ đĩa
            self.clean_valid.flush()

            self._pending_indices.clear()

    # ==================================
    # 8. GET ONE SAMPLE
    # ==================================

    def __getitem__(self, index):

        # ----------------------------------
        # Get noisy ECG and clean ECG
        # ----------------------------------

        noisy, clean = self.base_dataset[index]

        noisy = noisy.squeeze(0).numpy()
        clean = clean.squeeze(0).numpy()

        # ----------------------------------
        # WPD of noisy ECG
        # ----------------------------------

        noisy_coeff, noisy_paths = wpd_transform(
            noisy
        )

        # Kiểm tra thứ tự node WPD
        if self.paths is None:

            self.paths = noisy_paths

        elif self.paths != noisy_paths:

            raise RuntimeError(
                "WPD paths không nhất quán!"
            )

        # ----------------------------------
        # WPD of clean ECG
        # ----------------------------------

        is_cached = bool(
            self.clean_valid[index]
        )

        is_pending = (
            index in self._pending_indices
        )

        if not is_cached and not is_pending:

            clean_coeff, clean_paths = wpd_transform(
                clean
            )

            if clean_paths != noisy_paths:

                raise RuntimeError(
                    "WPD paths của noisy và clean không khớp!"
                )

            # Ghi hệ số vào cache
            self.clean_cache[index] = clean_coeff

            # Chưa đánh dấu hợp lệ ngay tại đây.
            # Chờ flush_cache() ghi hệ số trước.
            self._pending_indices.add(index)

            # Flush định kỳ sau 64 mẫu
            if len(self._pending_indices) >= 64:

                self.flush_cache()

        # ----------------------------------
        # Read clean WPD coefficients
        # ----------------------------------

        clean_coeff = np.array(
            self.clean_cache[index],
            dtype=np.float32,
            copy=True
        )

        # ----------------------------------
        # Convert to Tensor
        # ----------------------------------

        noisy_tensor = torch.from_numpy(
            np.ascontiguousarray(
                noisy_coeff[None, :, :]
            )
        )

        clean_tensor = torch.from_numpy(
            np.ascontiguousarray(
                clean_coeff[None, :, :]
            )
        )

        return noisy_tensor, clean_tensor
