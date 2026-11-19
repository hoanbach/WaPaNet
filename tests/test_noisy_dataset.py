
from noisy_dataset import WaPaNoisyDataset
import numpy as np

# Tạo Dataset train
dataset = WaPaNoisyDataset(
    split="train",
    seed=42
)

print("\n===== DATASET TEST =====")

print("Dataset length:", len(dataset))

# Lấy thử một mẫu
noisy, clean = dataset[0]

print("Noisy shape:", noisy.shape)
print("Clean shape:", clean.shape)

print("Noisy dtype:", noisy.dtype)
print("Clean dtype:", clean.dtype)

print("Noisy min:", noisy.min().item())
print("Noisy max:", noisy.max().item())

print("Clean min:", clean.min().item())
print("Clean max:", clean.max().item())

# Kiểm tra SNR
noisy_np = noisy.numpy()[0]
clean_np = clean.numpy()[0]

noise = noisy_np - clean_np

snr = 10 * np.log10(
    np.mean(clean_np.astype(np.float64) ** 2)
    /
    np.mean(noise.astype(np.float64) ** 2)
)

print("Actual SNR:", snr, "dB")

print("\n===== TEST COMPLETED =====")

