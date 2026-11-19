
import wfdb
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.signal import butter, sosfiltfilt

FS = 360
ROOT = Path("data/mitdb")

# Butterworth bandpass 0.67–100 Hz
sos = butter(
    4,
    [0.67, 100],
    btype="bandpass",
    fs=FS,
    output="sos"
)

records_to_check = ["100", "107", "213"]

fig, axes = plt.subplots(
    len(records_to_check),
    1,
    figsize=(14, 9)
)

for ax, record_name in zip(axes, records_to_check):

    record_path = ROOT / record_name
    for record_name in ["100", "107", "213"]:

        header_path = ROOT / f"{record_name}.hea"

        print(f"\n===== HEADER RECORD {record_name} =====")

        with open(header_path, "r") as f:
            print(f.read())

    ecg, fields = wfdb.rdsamp(str(record_path))

    channel_names = fields["sig_name"]
    mlii_index = channel_names.index("MLII")

    clean_raw = ecg[:, mlii_index]
    clean_filtered = sosfiltfilt(sos, clean_raw)

    print(f"\n===== RECORD {record_name} =====")
    print("Channel:", channel_names[mlii_index])
    print("Unit:", fields["units"][mlii_index])
    print("ADC gain:", fields.get("adc_gain", "Not available"))
    print("Raw min:", np.min(clean_raw))
    print("Raw max:", np.max(clean_raw))
    print("Filtered min:", np.min(clean_filtered))
    print("Filtered max:", np.max(clean_filtered))
    print("Filtered mean:", np.mean(clean_filtered))
    print("Filtered std:", np.std(clean_filtered))
    print("Filtered RMS:", np.sqrt(np.mean(clean_filtered ** 2)))

    # Plot the first 10 seconds
    samples = 10 * FS
    time = np.arange(samples) / FS

    ax.plot(time, clean_filtered[:samples])
    ax.set_title(f"Record {record_name}")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude (mV)")
    ax.grid(True)

plt.tight_layout()
plt.show()

print("\n\n========== HEADER INFORMATION ==========")

for record_name in ["100", "107", "213"]:

    header_path = ROOT / f"{record_name}.hea"

    print(f"\n===== HEADER RECORD {record_name} =====")

    with open(header_path, "r") as f:
        print(f.read())