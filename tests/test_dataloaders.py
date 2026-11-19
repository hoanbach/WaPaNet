
import torch

from src.dataloaders import create_dataloaders


train_loader, val_loader, test_loader = create_dataloaders(
    batch_size=16,
    seed=42,
    num_workers=0
)

print("\n========== DATALOADER TEST ==========")

# Kiểm tra Training
noisy, clean = next(iter(train_loader))

print("\nTRAIN")
print("Noisy shape:", noisy.shape)
print("Clean shape:", clean.shape)
print("Number of batches:", len(train_loader))

# Kiểm tra Validation
noisy, clean, conditions, snrs = next(iter(val_loader))

print("\nVALIDATION")
print("Noisy shape:", noisy.shape)
print("Clean shape:", clean.shape)
print("Conditions:", conditions[:5])
print("SNR:", snrs[:5])
print("Number of batches:", len(val_loader))

# Kiểm tra Test
noisy, clean, conditions, snrs = next(iter(test_loader))

print("\nTEST")
print("Noisy shape:", noisy.shape)
print("Clean shape:", clean.shape)
print("Number of batches:", len(test_loader))

print("\nDevice available:", torch.cuda.is_available())
print("\nDATALOADER TEST PASSED")
