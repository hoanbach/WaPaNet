import csv
import time
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.wapanet import WaPaNet
from src.dataloaders import create_dataloaders


# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 42

BATCH_SIZE = 16
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.0

MAX_EPOCHS = 50
PATIENCE = 10

# In tiến độ sau mỗi N batches
TRAIN_LOG_INTERVAL = 10
VAL_LOG_INTERVAL = 100

CHECKPOINT_DIR = Path("checkpoints")
LOG_DIR = Path("results/logs")

# Best: mô hình có Validation Loss tốt nhất, dùng để evaluate
BEST_CHECKPOINT_PATH = CHECKPOINT_DIR / "wapanet_best.pth"

# Last: trạng thái ở Epoch hoàn thành gần nhất, dùng để resume
LAST_CHECKPOINT_PATH = CHECKPOINT_DIR / "wapanet_last.pth"

HISTORY_PATH = LOG_DIR / "training_history.csv"


# ==========================================
# 2. SET RANDOM SEED
# ==========================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_rng_state():
    """Lưu trạng thái random để lần chạy sau tiếp tục gần nhất có thể."""
    state = {
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }

    if torch.cuda.is_available():
        state["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()

    return state


def restore_rng_state(checkpoint):
    """Khôi phục trạng thái random nếu checkpoint có lưu."""
    if "python_rng_state" in checkpoint:
        random.setstate(checkpoint["python_rng_state"])

    if "numpy_rng_state" in checkpoint:
        np.random.set_state(checkpoint["numpy_rng_state"])

    if "torch_rng_state" in checkpoint:
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())

    if (
        torch.cuda.is_available()
        and "cuda_rng_state_all" in checkpoint
    ):
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])


# Đặt seed trước khi khởi tạo model và DataLoader
set_seed(SEED)


# ==========================================
# 3. DEVICE
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device, flush=True)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0), flush=True)


# ==========================================
# 4. CREATE DIRECTORIES
# ==========================================

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 5. LOAD DATA
# ==========================================

print("\n========== LOADING DATA ==========", flush=True)

train_loader, val_loader, _ = create_dataloaders(
    batch_size=BATCH_SIZE,
    seed=SEED,
    num_workers=0,
    include_test=False
)

print("Training batches:", len(train_loader), flush=True)
print("Validation batches:", len(val_loader), flush=True)


# ==========================================
# 6. INITIALIZE MODEL AND OPTIMIZER
# ==========================================

model = WaPaNet().to(device)

criterion = nn.L1Loss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

print(
    "\nModel parameters:",
    sum(p.numel() for p in model.parameters()),
    flush=True
)


# ==========================================
# 7. TRAINING FUNCTION
# ==========================================

def train_one_epoch(model, loader, optimizer, criterion, epoch):

    model.train()

    total_loss = 0.0
    total_samples = 0

    total_batches = len(loader)
    start_time = time.perf_counter()

    print(
        f"\n[Epoch {epoch}] TRAINING STARTED",
        flush=True
    )

    for batch_idx, (noisy, clean) in enumerate(loader, start=1):

        noisy = noisy.to(device, non_blocking=True)
        clean = clean.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        output = model(noisy)
        loss = criterion(output, clean)

        loss.backward()
        optimizer.step()

        batch_size = noisy.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

        if (
            batch_idx == 1
            or batch_idx % TRAIN_LOG_INTERVAL == 0
            or batch_idx == total_batches
        ):
            elapsed = time.perf_counter() - start_time
            average_time = elapsed / batch_idx
            remaining = (total_batches - batch_idx) * average_time
            current_loss = total_loss / total_samples

            print(
                f"[Train] "
                f"Epoch {epoch:02d} | "
                f"Batch {batch_idx:04d}/{total_batches:04d} | "
                f"Loss: {current_loss:.6f} | "
                f"Elapsed: {elapsed / 60:.1f} min | "
                f"ETA: {remaining / 60:.1f} min",
                flush=True
            )

    return total_loss / total_samples


# ==========================================
# 8. VALIDATION FUNCTION
# ==========================================

def validate(model, loader, criterion, epoch):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    total_batches = len(loader)
    start_time = time.perf_counter()

    print(
        f"\n[Epoch {epoch}] VALIDATION STARTED",
        flush=True
    )

    with torch.inference_mode():

        for batch_idx, (noisy, clean, _, _) in enumerate(
            loader,
            start=1
        ):
            noisy = noisy.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)

            output = model(noisy)
            loss = criterion(output, clean)

            batch_size = noisy.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            if (
                batch_idx == 1
                or batch_idx % VAL_LOG_INTERVAL == 0
                or batch_idx == total_batches
            ):
                elapsed = time.perf_counter() - start_time
                average_time = elapsed / batch_idx
                remaining = (total_batches - batch_idx) * average_time
                current_loss = total_loss / total_samples

                print(
                    f"[Val] "
                    f"Epoch {epoch:02d} | "
                    f"Batch {batch_idx:04d}/{total_batches:04d} | "
                    f"Loss: {current_loss:.6f} | "
                    f"Elapsed: {elapsed / 60:.1f} min | "
                    f"ETA: {remaining / 60:.1f} min",
                    flush=True
                )

    return total_loss / total_samples


# ==========================================
# 9. SAVE AND LOAD CHECKPOINT
# ==========================================

def save_checkpoint(path, checkpoint):
    """
    Lưu checkpoint an toàn:
    ghi ra file tạm trước, sau đó thay thế file chính.
    """
    temp_path = path.with_name(path.stem + ".tmp.pth")

    torch.save(checkpoint, temp_path)
    temp_path.replace(path)


def build_checkpoint(
    epoch,
    model,
    optimizer,
    train_loss,
    val_loss,
    best_val_loss,
    epochs_without_improvement,
    history,
    train_loader
):
    checkpoint = {
        "epoch": epoch,

        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),

        "train_loss": train_loss,
        "val_loss": val_loss,
        "best_val_loss": best_val_loss,
        "epochs_without_improvement": epochs_without_improvement,

        "history": history,

        # Random state toàn cục
        "rng_state": get_rng_state(),

        # Random state của DataLoader
        "train_loader_rng_state": train_loader.generator.get_state(),

        # Random state riêng của Dataset tạo nhiễu
        "train_dataset_rng_state":
            train_loader.dataset.base_dataset.rng.bit_generator.state,
    }

    return checkpoint


def load_resume_checkpoint(model, optimizer, train_loader):
    """
    Ưu tiên wapanet_last.pth.
    Nếu chưa có, dùng wapanet_best.pth cũ để tiếp tục.
    """
    if LAST_CHECKPOINT_PATH.exists():
        checkpoint_path = LAST_CHECKPOINT_PATH
    elif BEST_CHECKPOINT_PATH.exists():
        checkpoint_path = BEST_CHECKPOINT_PATH
        print(
            "\n[Resume] Chưa có last checkpoint. "
            "Sử dụng best checkpoint hiện có.",
            flush=True
        )
    else:
        print(
            "\n[Resume] Không tìm thấy checkpoint. "
            "Bắt đầu huấn luyện từ Epoch 1.",
            flush=True
        )
        return 1, float("inf"), 0, []

    print(
        f"\n[Resume] Loading checkpoint: {checkpoint_path}",
        flush=True
    )

    # weights_only=False cần thiết vì checkpoint có cả trạng thái RNG.
    # Chỉ tải checkpoint do chính chương trình này tạo ra.
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    if "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        print("[Resume] Optimizer state restored.", flush=True)
    else:
        print(
            "[Resume] Checkpoint không có optimizer state; "
            "optimizer sẽ bắt đầu với trạng thái mới.",
            flush=True
        )

    completed_epoch = int(checkpoint.get("epoch", 0))
    start_epoch = completed_epoch + 1

    best_val_loss = float(
        checkpoint.get(
            "best_val_loss",
            checkpoint.get("val_loss", float("inf"))
        )
    )

    epochs_without_improvement = int(
        checkpoint.get("epochs_without_improvement", 0)
    )

    history = checkpoint.get("history", None)

    # Tương thích với checkpoint cũ: nếu chưa lưu history trong checkpoint,
    # đọc lại file CSV và chỉ giữ các Epoch đã hoàn thành.
    if history is None:
        history = []

        if HISTORY_PATH.exists():
            with open(
                HISTORY_PATH,
                "r",
                newline="",
                encoding="utf-8"
            ) as file:
                reader = csv.DictReader(file)

                for row in reader:
                    row_epoch = int(row["epoch"])

                    if row_epoch <= completed_epoch:
                        history.append({
                            "epoch": row_epoch,
                            "train_loss": float(row["train_loss"]),
                            "val_loss": float(row["val_loss"]),
                            "time_seconds": float(row["time_seconds"]),
                        })

    # Khôi phục RNG sau khi đã khởi tạo model và DataLoader.
    if "rng_state" in checkpoint:
        restore_rng_state(checkpoint["rng_state"])
    # Khôi phục trạng thái random của DataLoader
    if "train_loader_rng_state" in checkpoint:
        train_loader.generator.set_state(
            checkpoint["train_loader_rng_state"]
        )

    # Khôi phục trạng thái random của Dataset tạo nhiễu
    if "train_dataset_rng_state" in checkpoint:
        train_loader.dataset.base_dataset.rng.bit_generator.state = (
            checkpoint["train_dataset_rng_state"]
        )

    print(f"[Resume] Completed epoch: {completed_epoch}", flush=True)
    print(f"[Resume] Next epoch: {start_epoch}", flush=True)
    print(f"[Resume] Best validation loss: {best_val_loss:.6f}", flush=True)
    print(
        f"[Resume] Epochs without improvement: "
        f"{epochs_without_improvement}",
        flush=True
    )

    return (
        start_epoch,
        best_val_loss,
        epochs_without_improvement,
        history
    )


# ==========================================
# 10. SAVE TRAINING HISTORY
# ==========================================

def save_history(history):

    temp_path = HISTORY_PATH.with_name(
        HISTORY_PATH.stem + ".tmp.csv"
    )

    with open(temp_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "epoch",
                "train_loss",
                "val_loss",
                "time_seconds"
            ]
        )

        writer.writeheader()
        writer.writerows(history)

    temp_path.replace(HISTORY_PATH)


# ==========================================
# 11. RESUME OR START TRAINING
# ==========================================

(
    start_epoch,
    best_val_loss,
    epochs_without_improvement,
    history
) = load_resume_checkpoint(
    model,
    optimizer,
    train_loader
)

print("\n========== START TRAINING ==========", flush=True)
print(f"Starting from Epoch: {start_epoch}", flush=True)
print(f"Maximum Epochs: {MAX_EPOCHS}", flush=True)

training_start = time.perf_counter()
last_completed_epoch = start_epoch - 1


# ==========================================
# 12. TRAINING LOOP
# ==========================================

try:

    for epoch in range(start_epoch, MAX_EPOCHS + 1):

        epoch_start = time.perf_counter()

        # --------------------------------------
        # Training
        # --------------------------------------

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            epoch
        )

        # --------------------------------------
        # Validation
        # --------------------------------------

        val_loss = validate(
            model,
            val_loader,
            criterion,
            epoch
        )

        epoch_time = time.perf_counter() - epoch_start

        # --------------------------------------
        # Update history
        # --------------------------------------

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "time_seconds": epoch_time
        })

        save_history(history)

        # --------------------------------------
        # Print epoch results
        # --------------------------------------

        print(
            f"\n========== EPOCH {epoch:02d} COMPLETED ==========",
            flush=True
        )

        print(f"Train Loss: {train_loss:.6f}", flush=True)
        print(f"Validation Loss: {val_loss:.6f}", flush=True)
        print(
            f"Epoch Time: {epoch_time / 60:.2f} minutes",
            flush=True
        )

        # --------------------------------------
        # Update best model / early stopping
        # --------------------------------------

        improved = val_loss < best_val_loss

        if improved:
            best_val_loss = val_loss
            epochs_without_improvement = 0

            print(
                "-> Validation improved. Best model updated.",
                flush=True
            )

        else:
            epochs_without_improvement += 1

            print(
                f"-> No improvement: "
                f"{epochs_without_improvement}/{PATIENCE}",
                flush=True
            )

        # --------------------------------------
        # Build complete checkpoint
        # --------------------------------------

        checkpoint = build_checkpoint(
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            train_loss=train_loss,
            val_loss=val_loss,
            best_val_loss=best_val_loss,
            epochs_without_improvement=epochs_without_improvement,
            history=history,
            train_loader=train_loader
        )

        # Save best checkpoint only when validation improves.
        if improved:
            save_checkpoint(BEST_CHECKPOINT_PATH, checkpoint)

            print(
                f"-> Best checkpoint saved: {BEST_CHECKPOINT_PATH}",
                flush=True
            )

        # Save latest completed epoch every time.
        # This is the checkpoint used for Resume Training.
        save_checkpoint(LAST_CHECKPOINT_PATH, checkpoint)

        print(
            f"-> Latest checkpoint saved: {LAST_CHECKPOINT_PATH}",
            flush=True
        )

        last_completed_epoch = epoch

        # --------------------------------------
        # Early stopping
        # --------------------------------------

        if epochs_without_improvement >= PATIENCE:
            print(
                "\nEarly stopping triggered.",
                flush=True
            )
            break


except KeyboardInterrupt:

    print(
        "\n\n[STOP] Training interrupted by Ctrl+C.",
        flush=True
    )

    print(
        f"[STOP] Latest fully completed epoch: "
        f"{last_completed_epoch}",
        flush=True
    )

    print(
        "The next run will resume from the latest saved checkpoint. "
        "An unfinished epoch will be repeated.",
        flush=True
    )


# ==========================================
# 13. TRAINING SUMMARY
# ==========================================

total_training_time = time.perf_counter() - training_start

print(
    "\n========== TRAINING SESSION ENDED ==========",
    flush=True
)

print("Best validation loss:", best_val_loss, flush=True)
print("Best checkpoint:", BEST_CHECKPOINT_PATH, flush=True)
print("Latest checkpoint:", LAST_CHECKPOINT_PATH, flush=True)
print("Training history:", HISTORY_PATH, flush=True)
print("Latest completed epoch:", last_completed_epoch, flush=True)

print(
    f"Time in this session: "
    f"{total_training_time / 3600:.2f} hours",
    flush=True
)

if start_epoch > MAX_EPOCHS:
    print(
        "The checkpoint has already reached MAX_EPOCHS. "
        "Increase MAX_EPOCHS if you want to train longer.",
        flush=True
    )
