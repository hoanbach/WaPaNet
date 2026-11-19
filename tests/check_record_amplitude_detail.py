import wfdb
import numpy as np
from pathlib import Path
from scipy.signal import butter, sosfiltfilt, find_peaks

FS = 360
ROOT = Path("data/mitdb")

sos = butter(
    4,
    [0.67, 100],
    btype="bandpass",
    fs=FS,
    output="sos"
)

for record_name in ["100", "107", "213"]:

    record_path = ROOT / record_name

    ecg, fields = wfdb.rdsamp(str(record_path))

    mlii_index = fields["sig_name"].index("MLII")

    raw = ecg[:, mlii_index]
    signal = sosfiltfilt(sos, raw)

    # Chỉ phân tích 10 giây đầu
    signal = signal[:10 * FS]

    # Tìm các đỉnh R có khoảng cách tối thiểu 0.3 giây
    peaks, _ = find_peaks(
        signal,
        distance=int(0.3 * FS),
        prominence=0.3
    )

    print(f"\n========== RECORD {record_name} ==========")

    print("Minimum:", np.min(signal))
    print("Maximum:", np.max(signal))
    print("RMS:", np.sqrt(np.mean(signal ** 2)))
    print("Standard deviation:", np.std(signal))
    print("Number of detected peaks:", len(peaks))

    if len(peaks) > 0:
        print("Peak amplitudes:", np.round(signal[peaks], 3))
        print("Median peak amplitude:", np.median(signal[peaks]))
        