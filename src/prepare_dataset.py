
import wfdb
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.signal import butter, sosfiltfilt


# ==========================================
# 1. CONFIGURATION
# ==========================================

FS = 360

SEGMENT_LENGTH = 8192
OVERLAP = 0.5
STRIDE = int(SEGMENT_LENGTH * (1 - OVERLAP))

ROOT_MITDB = Path("data/mitdb")


# ==========================================
# 2. CREATE BANDPASS FILTER
# ==========================================

sos = butter(
    4,
    [0.67, 100],
    btype="bandpass",
    fs=FS,
    output="sos"
)


# ==========================================
# 3. FIND MIT-BIH RECORDS
# ==========================================

record_files = sorted(ROOT_MITDB.glob("*.hea"))

record_names = [file.stem for file in record_files]

print("===== MIT-BIH DATASET =====")
print("Number of records found:", len(record_names))


# ==========================================
# 4. LOAD, FILTER AND SEGMENT ALL RECORDS
# ==========================================



all_segments = []
segment_record_ids = []
used_records = []
skipped_records = []

for record_name in record_names:

    record_path = ROOT_MITDB / record_name

    # Load ECG record
    ecg, fields = wfdb.rdsamp(str(record_path))

    channel_names = fields["sig_name"]

    # Check whether MLII channel exists
    if "MLII" not in channel_names:
        skipped_records.append(record_name)
        continue

    # Select MLII channel
    mlii_index = channel_names.index("MLII")
    clean_raw = ecg[:, mlii_index]

    # Bandpass filtering
    clean_filtered = sosfiltfilt(sos, clean_raw)

    # Sliding window segmentation
    record_segments = []

    for start in range(
        0,
        len(clean_filtered) - SEGMENT_LENGTH + 1,
        STRIDE
    ):

        end = start + SEGMENT_LENGTH

        segment = clean_filtered[start:end]

        record_segments.append(segment)

        # Save record ID for this segment
        segment_record_ids.append(record_name)

    # Convert segments to float32
    record_segments = np.asarray(
        record_segments,
        dtype=np.float32
    )

    # Add segments to the complete dataset
    if len(record_segments) > 0:
        all_segments.append(record_segments)
        used_records.append(record_name)

    print(
        f"Record {record_name}: "
        f"{len(record_segments)} segments"
    )


# Combine segments from all records
segments = np.concatenate(all_segments, axis=0)




# ==========================================
# 5. GLOBAL ENERGY-BASED SCREENING
# ==========================================

# ==========================================
# 5. SIGNAL QUALITY SCREENING
# ==========================================

all_record_ids = np.asarray(segment_record_ids)

def check_segment_quality(segment):
    """
    Kiểm tra các lỗi thu nhận rõ ràng.
    Không loại segment chỉ vì năng lượng hoặc biên độ cao/thấp.
    """

    # 1. Flatline: tín hiệu gần như không thay đổi
    signal_std = np.std(segment)

    if signal_std < 1e-4:
        return False, "flatline"

    # 2. Clipping: nhiều mẫu tập trung tại cùng một biên cực trị
    signal_min = np.min(segment)
    signal_max = np.max(segment)

    tolerance = 1e-6

    min_count = np.sum(np.abs(segment - signal_min) < tolerance)
    max_count = np.sum(np.abs(segment - signal_max) < tolerance)

    clipping_ratio = (min_count + max_count) / len(segment)

    if clipping_ratio > 0.01:
        return False, "possible_clipping"

    return True, "valid"


# Kiểm tra từng segment
valid_mask = np.zeros(len(segments), dtype=bool)
quality_labels = []

for i, segment in enumerate(segments):

    is_valid, reason = check_segment_quality(segment)

    valid_mask[i] = is_valid
    quality_labels.append(reason)


# Giữ lại các segment hợp lệ
clean_segments = segments[valid_mask]
clean_record_ids = all_record_ids[valid_mask]


# Thống kê kết quả
print("\n===== SIGNAL QUALITY SCREENING =====")

print("Total segments:", len(segments))
print("Kept segments:", len(clean_segments))
print("Removed segments:", len(segments) - len(clean_segments))

print("\n===== SCREENING BY RECORD =====")

for record_id in np.unique(all_record_ids):

    record_mask = all_record_ids == record_id

    total = np.sum(record_mask)
    kept = np.sum(record_mask & valid_mask)
    removed = total - kept

    print(
        f"Record {record_id}: "
        f"Total={total}, "
        f"Kept={kept}, "
        f"Removed={removed}"
    )

print("\n===== REMOVAL REASONS =====")

for reason in np.unique(quality_labels):

    count = quality_labels.count(reason)

    print(f"{reason}: {count}")



# ==========================================
# 6. RECORD-LEVEL DATA SPLITTING
# ==========================================

# Record IDs for each dataset
TRAIN_RECORDS = [
    "100", "101", "103", "105", "106", "107",
    "108", "109", "111", "112", "113", "114",
    "115", "116", "117", "118", "119", "121",
    "122", "123", "124", "200", "201", "202",
    "203", "205", "207", "208", "209", "210",
    "212", "213"
]

VAL_RECORDS = [
    "214", "215", "217", "219", "220",
    "221", "222", "223", "228"
]

TEST_RECORDS = [
    "230", "231", "232", "233", "234"
]

# Create masks based on record IDs
train_mask = np.isin(clean_record_ids, TRAIN_RECORDS)
val_mask = np.isin(clean_record_ids, VAL_RECORDS)
test_mask = np.isin(clean_record_ids, TEST_RECORDS)

# Split clean ECG segments
X_train = clean_segments[train_mask]
X_val = clean_segments[val_mask]
X_test = clean_segments[test_mask]

# Split corresponding record IDs
train_record_ids = clean_record_ids[train_mask]
val_record_ids = clean_record_ids[val_mask]
test_record_ids = clean_record_ids[test_mask]

# Check whether all segments have been assigned
assigned_mask = train_mask | val_mask | test_mask

print("\n===== RECORD-LEVEL DATA SPLITTING =====")

print("Train records:", len(np.unique(train_record_ids)))
print("Validation records:", len(np.unique(val_record_ids)))
print("Test records:", len(np.unique(test_record_ids)))

print("\nTrain shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Test shape:", X_test.shape)

print("\nUnassigned segments:", np.sum(~assigned_mask))

print("\nTotal segments after splitting:",
      len(X_train) + len(X_val) + len(X_test))

# ==========================================
# 6. DISPLAY DATASET INFORMATION
# ==========================================

total_segments = len(segments)
kept_segments = len(clean_segments)
removed_segments = total_segments - kept_segments

print("\n===== DATASET SUMMARY =====")

print("Records found:", len(record_names))
print("Records used:", len(used_records))
print("Records skipped:", skipped_records)

print("\n===== SEGMENTATION RESULTS =====")

print("Segment length:", SEGMENT_LENGTH)
print("Overlap:", OVERLAP * 100, "%")
print("Stride:", STRIDE)
print("Total segments:", total_segments)
print("Segments shape:", segments.shape)

print("\n===== SIGNAL QUALITY SCREENING =====")

print("Kept segments:", kept_segments)
print("Removed segments:", removed_segments)
print("Clean dataset shape:", clean_segments.shape)

print("Record IDs shape:", clean_record_ids.shape)
print("Unique records:", np.unique(clean_record_ids))
# ==========================================
# 7. PLOT FIRST CLEAN SEGMENT
# ==========================================

time_axis = np.arange(SEGMENT_LENGTH) / FS

plt.figure(figsize=(14, 4))

plt.plot(time_axis, clean_segments[0])

plt.title("First Clean ECG Segment - MIT-BIH")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude (mV)")
plt.grid(True)

plt.tight_layout()
plt.show()


# ==========================================
# 8. INSPECT SELECTED ECG RECORDS
# ==========================================

selected_records = ["107", "213", "222", "232"]

fig, axes = plt.subplots(
    len(selected_records),
    1,
    figsize=(14, 10)
)

time_axis = np.arange(SEGMENT_LENGTH) / FS

for ax, record_id in zip(axes, selected_records):

    # Find the first segment belonging to this record
    indices = np.where(clean_record_ids == record_id)[0]

    if len(indices) == 0:
        continue

    segment = clean_segments[indices[0]]

    ax.plot(time_axis, segment, linewidth=0.7)

    ax.set_title(f"Record {record_id}")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude (mV)")
    ax.grid(True)

plt.tight_layout()
plt.show()


# ==========================================
# 8. INSPECT ALL SEGMENTS IN SELECTED RECORDS
# ==========================================

selected_records = ["107", "213", "222", "232"]

print("\n===== ECG RECORD QUALITY ANALYSIS =====")

for record_id in selected_records:

    indices = np.where(clean_record_ids == record_id)[0]

    record_segments = clean_segments[indices]

    # Calculate RMS for every segment
    rms_values = np.sqrt(
        np.mean(record_segments ** 2, axis=1)
    )

    # Calculate peak-to-peak for every segment
    ptp_values = np.ptp(record_segments, axis=1)

    print(f"\nRecord {record_id}")
    print("Number of segments:", len(indices))

    print("\nRMS:")
    print("Min:", np.min(rms_values))
    print("Median:", np.median(rms_values))
    print("Max:", np.max(rms_values))

    print("\nPeak-to-peak:")
    print("Min:", np.min(ptp_values))
    print("Median:", np.median(ptp_values))
    print("Max:", np.max(ptp_values))

# ==========================================
# 9. SAVE PREPROCESSED DATASET
# ==========================================

from pathlib import Path

# Create output directory
output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

# Record-level split
train_records = [
    "100", "101", "103", "105", "106", "107", "108", "109",
    "111", "112", "113", "114", "115", "116", "117", "118",
    "119", "121", "122", "123", "124", "200", "201", "202",
    "203", "205", "207", "208", "209", "210", "212", "213"
]

val_records = [
    "214", "215", "217", "219", "220", "221", "222", "223", "228"
]

test_records = [
    "230", "231", "232", "233", "234"
]

# Save dataset
output_path = output_dir / "mitdb_clean_split.npz"

np.savez_compressed(
    output_path,
    clean_segments=clean_segments,
    record_ids=clean_record_ids,
    train_records=np.array(train_records),
    val_records=np.array(val_records),
    test_records=np.array(test_records),
    sampling_frequency=360,
    segment_length=8192,
    stride=4096
)

print("\n===== DATASET SAVED =====")
print("File:", output_path)
print("Clean segments:", clean_segments.shape)
print("Record IDs:", clean_record_ids.shape)