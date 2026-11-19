import wfdb
import matplotlib.pyplot as plt
from pathlib import Path

root = Path("data/nstdb")

noise_records = ["bw", "ma", "em"]
duration = 5  # Xem 5 giây đầu tiên

fig, axes = plt.subplots(3, 1, figsize=(14, 9))

for i, record in enumerate(noise_records):
    signal, fields = wfdb.rdsamp(str(root / record))

    fs = fields["fs"]
    n_samples = int(duration * fs)

    time = [j / fs for j in range(n_samples)]

    axes[i].plot(time, signal[:n_samples, 0], label="noise1")
    axes[i].plot(time, signal[:n_samples, 1], label="noise2")

    axes[i].set_title(record.upper())
    axes[i].set_xlabel("Time (s)")
    axes[i].set_ylabel("Amplitude (mV)")
    axes[i].legend()
    axes[i].grid(True)

plt.tight_layout()
plt.savefig("results/figures/noise_channels.png", dpi=300)
plt.show()