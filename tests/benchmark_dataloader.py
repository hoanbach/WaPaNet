
import time

from src.dataloaders import create_dataloaders

train_loader, val_loader, _ = create_dataloaders(
    batch_size=16,
    seed=42,
    num_workers=0
)

def benchmark(loader, name, max_batches=50):
    start = time.perf_counter()

    for i, batch in enumerate(loader):
        if i + 1 >= max_batches:
            break

    elapsed = time.perf_counter() - start

    print(f"\n{name}")
    print(f"Batches processed: {i + 1}")
    print(f"Total time: {elapsed:.2f} seconds")
    print(f"Average time/batch: {elapsed / (i + 1):.4f} seconds")


benchmark(train_loader, "TRAIN")
benchmark(val_loader, "VALIDATION")
