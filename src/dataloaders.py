
import torch
from torch.utils.data import DataLoader

from .wpd_dataset import WaPaWPDDataset
from .wpd_evaluation_dataset import WaPaWPDEvaluationDataset


def create_dataloaders(
    batch_size=16,
    seed=42,
    num_workers=0,
    include_test=False
):
    # Kiểm tra thiết bị
    pin_memory = torch.cuda.is_available()

    # 1. Training dataset
    train_dataset = WaPaWPDDataset(
        split="train",
        seed=seed
    )

    # 2. Validation dataset
    val_dataset = WaPaWPDEvaluationDataset(
        split="val",
        seed=2026
    )

    # 3. Test dataset: chỉ tạo khi được yêu cầu
    test_dataset = None

    if include_test:
        test_dataset = WaPaWPDEvaluationDataset(
            split="test",
            seed=2026
        )

    # Generator kiểm soát thứ tự shuffle
    generator = torch.Generator()
    generator.manual_seed(seed)

    # Training DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
        drop_last=False
    )

    # Validation DataLoader
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )

    # Test DataLoader
    test_loader = None

    if test_dataset is not None:
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False
        )

    return train_loader, val_loader, test_loader
