
import torch
from wapanet import WaPaNet


def main():

    # Select GPU if available
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # Create model
    model = WaPaNet().to(device)

    # Create a batch of 4 WPD samples
    x = torch.randn(4, 1, 64, 128).to(device)

    # Forward pass
    with torch.no_grad():
        y = model(x)

    print("Input shape :", x.shape)
    print("Output shape:", y.shape)

    # Count parameters
    total_params = sum(
        p.numel() for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Total parameters:", total_params)
    print("Trainable parameters:", trainable_params)

    # Check output shape
    assert y.shape == x.shape

    print("\nWAPANET TEST PASSED")


if __name__ == "__main__":
    main()
