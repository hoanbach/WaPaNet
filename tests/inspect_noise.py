
import wfdb
import numpy as np
from pathlib import Path

# Thu muc chua du lieu NSTDB
root = Path("data/nstdb")

# Ba loai nhieu can kiem tra
noise_records = ["bw", "ma", "em"]

for record in noise_records:
    signal, fields = wfdb.rdsamp(str(root / record))

    print(f"\n===== {record.upper()} =====")
    print("Sampling rate:", fields["fs"], "Hz")
    print("Signal shape:", signal.shape)

    for i, channel in enumerate(fields["sig_name"]):
        x = signal[:, i]

        print(f"\nChannel: {channel}")
        print(f"  Min:  {np.min(x):.4f}")
        print(f"  Max:  {np.max(x):.4f}")
        print(f"  Mean: {np.mean(x):.4f}")
        print(f"  Std:  {np.std(x):.4f}")

    correlation = np.corrcoef(signal.T)[0, 1]
    print(f"\nCorrelation: {correlation:.4f}")
