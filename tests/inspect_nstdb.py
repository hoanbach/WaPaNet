
from pathlib import Path
import wfdb
import numpy as np

# Thư mục dữ liệu NSTDB
DATA_DIR = Path("data/nstdb")

print("===== KIEM TRA NSTDB =====")

# Tìm tất cả file header WFDB
header_files = sorted(DATA_DIR.rglob("*.hea"))

if not header_files:
    print("KHONG TIM THAY FILE .hea")
else:
    for header in header_files:
        record_path = header.with_suffix("")

        try:
            record = wfdb.rdrecord(str(record_path))

            print("\n------------------------------")
            print("Record:", header.stem)
            print("Path:", record_path)
            print("Sampling frequency:", record.fs)
            print("Number of samples:", record.sig_len)
            print("Number of channels:", record.n_sig)
            print("Channel names:", record.sig_name)

            for i, channel in enumerate(record.sig_name):
                signal = record.p_signal[:, i]

                print(
                    f"  Channel {channel}: "
                    f"min={np.min(signal):.5f}, "
                    f"max={np.max(signal):.5f}, "
                    f"std={np.std(signal):.5f}"
                )

        except Exception as error:
            print("LOI DOC:", header)
            print(error)

print("\n===== KIEM TRA HOAN TAT =====")
