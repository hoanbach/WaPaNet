# ============================================================
# evaluate.py
# Evaluate WaPa-Net on TEST dataset
# ============================================================

import os
import csv
import time
import numpy as np
import pandas as pd
import torch

import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from .wapanet import WaPaNet
from .wpd_transform import wpd_transform, inverse_wpd
from .wpd_evaluation_dataset import WaPaWPDEvaluationDataset


# ============================================================
# 1. CONFIGURATION
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 16
SEED = 2026

CHECKPOINT_PATH = "checkpoints/wapanet_best.pth"

RESULT_DIR = "results/evaluation"

METRIC_DIR = os.path.join(
    RESULT_DIR,
    "metrics"
)

PLOT_DIR = os.path.join(
    RESULT_DIR,
    "plots"
)

os.makedirs(METRIC_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)


# ============================================================
# 2. METRIC FUNCTIONS
# ============================================================

def calculate_snr(clean, signal):
    """
    SNR between clean signal and observed signal.

    signal = clean + noise
    """

    clean = np.asarray(clean, dtype=np.float64)
    signal = np.asarray(signal, dtype=np.float64)

    noise = signal - clean

    signal_power = np.mean(clean ** 2)
    noise_power = np.mean(noise ** 2)

    if noise_power < 1e-12:
        return 100.0

    return 10.0 * np.log10(
        signal_power / noise_power
    )


def calculate_rmse(clean, signal):
    """
    Root Mean Square Error.
    """

    clean = np.asarray(clean, dtype=np.float64)
    signal = np.asarray(signal, dtype=np.float64)

    return np.sqrt(
        np.mean((clean - signal) ** 2)
    )


def calculate_prd(clean, signal):
    """
    Percentage Root Difference.

    PRD (%) = 100 * ||clean - signal|| / ||clean||
    """

    clean = np.asarray(clean, dtype=np.float64)
    signal = np.asarray(signal, dtype=np.float64)

    denominator = np.sum(clean ** 2)

    if denominator < 1e-12:
        return np.nan

    numerator = np.sum(
        (clean - signal) ** 2
    )

    return 100.0 * np.sqrt(
        numerator / denominator
    )


def calculate_ssim(clean, signal):
    """
    Global SSIM for WPD coefficient matrices.

    Compare the clean and reconstructed coefficient
    matrices using global statistics.
    """

    clean = np.asarray(clean, dtype=np.float64)
    signal = np.asarray(signal, dtype=np.float64)

    mu_x = np.mean(clean)
    mu_y = np.mean(signal)

    var_x = np.var(clean)
    var_y = np.var(signal)

    cov_xy = np.mean(
        (clean - mu_x) * (signal - mu_y)
    )

    dynamic_range = np.max(clean) - np.min(clean)

    if dynamic_range < 1e-12:
        dynamic_range = 1.0

    C1 = (0.01 * dynamic_range) ** 2
    C2 = (0.03 * dynamic_range) ** 2

    numerator = (
        (2 * mu_x * mu_y + C1)
        * (2 * cov_xy + C2)
    )

    denominator = (
        (mu_x ** 2 + mu_y ** 2 + C1)
        * (var_x + var_y + C2)
    )

    if denominator < 1e-12:
        return np.nan

    return numerator / denominator


# ============================================================
# 3. LOAD MODEL
# ============================================================

def load_model():

    print("=" * 60)
    print("LOADING WaPa-Net")
    print("=" * 60)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    model = WaPaNet(
        num_blocks=3
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print(f"Device: {DEVICE}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")

    if "epoch" in checkpoint:
        print(
            f"Best checkpoint epoch: "
            f"{checkpoint['epoch']}"
        )

    if "val_loss" in checkpoint:
        print(
            f"Best validation loss: "
            f"{checkpoint['val_loss']:.6f}"
        )

    return model


# ============================================================
# 4. LOAD TEST DATASET
# ============================================================

def load_test_dataset():

    print("=" * 60)
    print("LOADING TEST DATASET")
    print("=" * 60)

    test_dataset = WaPaWPDEvaluationDataset(
        split="test",
        seed=SEED
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    print(
        f"Number of test samples: "
        f"{len(test_dataset)}"
    )

    print(
        f"Number of batches: "
        f"{len(test_loader)}"
    )

    return test_dataset, test_loader


# ============================================================
# 5. EVALUATION
# ============================================================

def evaluate_model(model, test_dataset, test_loader):

    print("=" * 60)
    print("STARTING EVALUATION")
    print("=" * 60)

    sample_metrics = []

    start_time = time.time()

    sample_index = 0

    model.eval()

    with torch.no_grad():

        for batch_index, batch in enumerate(test_loader):

            noisy_coeff, clean_coeff, condition_names, target_snrs = batch

            noisy_coeff = noisy_coeff.to(DEVICE)

            # ------------------------------------------------
            # Model prediction
            # ------------------------------------------------

            predicted_coeff = model(
                noisy_coeff
            )

            predicted_coeff = (
                predicted_coeff
                .cpu()
                .numpy()
            )

            noisy_coeff = (
                noisy_coeff
                .cpu()
                .numpy()
            )

            clean_coeff = (
                clean_coeff
                .cpu()
                .numpy()
            )

            # ------------------------------------------------
            # Process each sample in batch
            # ------------------------------------------------

            batch_size = predicted_coeff.shape[0]

            for i in range(batch_size):

                current_index = sample_index

                clean_index = (
                    current_index
                    // test_dataset.n_conditions
                )

                condition_index = (
                    current_index
                    % test_dataset.n_conditions
                )

                # =============================================
                # 1. WPD coefficients
                # =============================================

                clean_wpd = clean_coeff[i, 0]

                noisy_wpd = noisy_coeff[i, 0]

                denoised_wpd = predicted_coeff[i, 0]

                # =============================================
                # 2. Recover time-domain signals
                # =============================================

                clean_time = (
                    test_dataset
                    .base_dataset
                    .clean_segments[clean_index]
                )

                noisy_time, _, _, _ = (
                    test_dataset
                    .base_dataset[current_index]
                )

                noisy_time = noisy_time.numpy()

                denoised_time = inverse_wpd(
                    denoised_wpd,
                    test_dataset.paths
                )

                # =============================================
                # 3. Calculate SNR
                # =============================================

                input_snr = calculate_snr(
                    clean_time,
                    noisy_time
                )

                output_snr = calculate_snr(
                    clean_time,
                    denoised_time
                )

                delta_snr = (
                    output_snr - input_snr
                )

                # =============================================
                # 4. Calculate RMSE
                # =============================================

                rmse_noisy = calculate_rmse(
                    clean_time,
                    noisy_time
                )

                rmse_denoised = calculate_rmse(
                    clean_time,
                    denoised_time
                )

                # =============================================
                # 5. Calculate PRD
                # =============================================

                prd_noisy = calculate_prd(
                    clean_time,
                    noisy_time
                )

                prd_denoised = calculate_prd(
                    clean_time,
                    denoised_time
                )

                # =============================================
                # 6. Calculate SSIM
                # =============================================

                ssim_noisy = calculate_ssim(
                    clean_wpd,
                    noisy_wpd
                )

                ssim_denoised = calculate_ssim(
                    clean_wpd,
                    denoised_wpd
                )

                # =============================================
                # 7. Save sample results
                # =============================================

                sample_metrics.append({

                    "sample_index": current_index,

                    "clean_index": clean_index,

                    "condition": condition_names[i],

                    "target_snr_db": float(
                        target_snrs[i]
                    ),

                    "input_snr_db": input_snr,

                    "output_snr_db": output_snr,

                    "delta_snr_db": delta_snr,

                    "rmse_noisy": rmse_noisy,

                    "rmse_denoised": rmse_denoised,

                    "rmse_reduction": (
                        rmse_noisy - rmse_denoised
                    ),

                    "prd_noisy_percent": prd_noisy,

                    "prd_denoised_percent": prd_denoised,

                    "prd_reduction": (
                        prd_noisy - prd_denoised
                    ),

                    "ssim_noisy": ssim_noisy,

                    "ssim_denoised": ssim_denoised,

                    "ssim_improvement": (
                        ssim_denoised - ssim_noisy
                    )
                })

                sample_index += 1

            # ------------------------------------------------
            # Progress
            # ------------------------------------------------

            if (
                batch_index + 1
            ) % 100 == 0:

                print(
                    f"Batch "
                    f"{batch_index + 1}/"
                    f"{len(test_loader)} "
                    f"| Samples: {sample_index}"
                )

    elapsed_time = (
        time.time() - start_time
    )

    print("=" * 60)
    print("EVALUATION COMPLETED")
    print("=" * 60)

    print(
        f"Total samples: {sample_index}"
    )

    print(
        f"Elapsed time: "
        f"{elapsed_time / 60:.2f} minutes"
    )

    return sample_metrics, elapsed_time


# ============================================================
# 6. SAVE SAMPLE METRICS
# ============================================================

def save_sample_metrics(sample_metrics):

    df = pd.DataFrame(
        sample_metrics
    )

    output_path = os.path.join(
        METRIC_DIR,
        "sample_metrics.csv"
    )

    df.to_csv(
        output_path,
        index=False
    )

    print(
        f"Saved: {output_path}"
    )

    return df


# ============================================================
# 7. SUMMARY BY CONDITION
# ============================================================

def create_summary_by_condition(df):

    metric_columns = [

        "input_snr_db",

        "output_snr_db",

        "delta_snr_db",

        "rmse_noisy",

        "rmse_denoised",

        "rmse_reduction",

        "prd_noisy_percent",

        "prd_denoised_percent",

        "prd_reduction",

        "ssim_noisy",

        "ssim_denoised",

        "ssim_improvement"
    ]

    grouped = (
        df
        .groupby(
            ["condition", "target_snr_db"]
        )[metric_columns]
        .agg(["mean", "std"])
    )

    grouped.columns = [
        f"{metric}_{stat}"
        for metric, stat
        in grouped.columns
    ]

    grouped = grouped.reset_index()

    output_path = os.path.join(
        METRIC_DIR,
        "summary_by_condition.csv"
    )

    grouped.to_csv(
        output_path,
        index=False
    )

    print(
        f"Saved: {output_path}"
    )

    return grouped


# ============================================================
# 8. OVERALL SUMMARY
# ============================================================

def create_overall_summary(df):

    metrics = {

        "SNR": {
            "before": "input_snr_db",
            "after": "output_snr_db",
            "better": "higher"
        },

        "RMSE": {
            "before": "rmse_noisy",
            "after": "rmse_denoised",
            "better": "lower"
        },

        "PRD": {
            "before": "prd_noisy_percent",
            "after": "prd_denoised_percent",
            "better": "lower"
        },

        "SSIM": {
            "before": "ssim_noisy",
            "after": "ssim_denoised",
            "better": "higher"
        }
    }

    rows = []

    for metric_name, config in metrics.items():

        before_column = config["before"]

        after_column = config["after"]

        before_mean = df[
            before_column
        ].mean()

        after_mean = df[
            after_column
        ].mean()

        before_std = df[
            before_column
        ].std()

        after_std = df[
            after_column
        ].std()

        change = (
            after_mean - before_mean
        )

        # Percentage change
        if abs(before_mean) > 1e-12:

            percentage_change = (
                change / abs(before_mean)
            ) * 100

        else:

            percentage_change = np.nan

        # Determine whether improvement occurred

        if config["better"] == "higher":

            improved = (
                after_mean > before_mean
            )

        else:

            improved = (
                after_mean < before_mean
            )

        rows.append({

            "metric": metric_name,

            "before_mean": before_mean,

            "before_std": before_std,

            "after_mean": after_mean,

            "after_std": after_std,

            "absolute_change": change,

            "percentage_change": percentage_change,

            "improved": improved

        })

    summary_df = pd.DataFrame(
        rows
    )

    output_path = os.path.join(
        METRIC_DIR,
        "overall_summary.csv"
    )

    summary_df.to_csv(
        output_path,
        index=False
    )

    print(
        f"Saved: {output_path}"
    )

    print("\nOVERALL SUMMARY")

    print(
        summary_df.to_string(
            index=False
        )
    )

    return summary_df


# ============================================================
# 9. PLOT METRIC VS SNR
# ============================================================

def plot_metric_vs_snr(
    summary_df,
    metric,
    ylabel,
    title,
    filename,
    higher_is_better=True
):

    mean_column = (
        f"{metric}_mean"
    )

    std_column = (
        f"{metric}_std"
    )

    conditions = (
        summary_df["condition"]
        .unique()
    )

    plt.figure(
        figsize=(10, 6)
    )

    for condition in conditions:

        condition_data = (
            summary_df[
                summary_df["condition"]
                == condition
            ]
            .sort_values(
                "target_snr_db"
            )
        )

        x = condition_data[
            "target_snr_db"
        ].values

        y = condition_data[
            mean_column
        ].values

        error = condition_data[
            std_column
        ].values

        plt.errorbar(

            x,

            y,

            yerr=error,

            marker="o",

            capsize=3,

            linewidth=1.5,

            label=condition
        )

    plt.xlabel(
        "Input SNR (dB)"
    )

    plt.ylabel(
        ylabel
    )

    plt.title(
        title
    )

    plt.xticks(
        [-10, -6, -2, 0, 2, 6, 10]
    )

    plt.grid(
        True,
        linestyle="--",
        alpha=0.5
    )

    plt.legend(
        title="Noise condition",
        fontsize=8
    )

    plt.tight_layout()

    output_path = os.path.join(
        PLOT_DIR,
        filename
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Saved: {output_path}"
    )



# ============================================================
# 10. GENERATE FOUR METRIC PLOTS
# ============================================================

def generate_metric_plots(summary_df):

    print("=" * 60)
    print("GENERATING METRIC PLOTS")
    print("=" * 60)

    # --------------------------------------------------------
    # 1. Delta SNR
    # Higher is better
    # --------------------------------------------------------

    plot_metric_vs_snr(

        summary_df=summary_df,

        metric="delta_snr_db",

        ylabel="Delta SNR (dB)",

        title="WaPa-Net: Delta SNR vs Input SNR",

        filename="delta_snr_vs_input_snr.png",

        higher_is_better=True
    )

    # --------------------------------------------------------
    # 2. RMSE
    # Lower is better
    # --------------------------------------------------------

    plot_metric_vs_snr(

        summary_df=summary_df,

        metric="rmse_denoised",

        ylabel="RMSE (mV)",

        title="WaPa-Net: RMSE vs Input SNR",

        filename="rmse_vs_input_snr.png",

        higher_is_better=False
    )

    # --------------------------------------------------------
    # 3. PRD
    # Lower is better
    # --------------------------------------------------------

    plot_metric_vs_snr(

        summary_df=summary_df,

        metric="prd_denoised_percent",

        ylabel="PRD (%)",

        title="WaPa-Net: PRD vs Input SNR",

        filename="prd_vs_input_snr.png",

        higher_is_better=False
    )

    # --------------------------------------------------------
    # 4. SSIM
    # Higher is better
    # --------------------------------------------------------

    plot_metric_vs_snr(

        summary_df=summary_df,

        metric="ssim_denoised",

        ylabel="SSIM",

        title="WaPa-Net: SSIM vs Input SNR",

        filename="ssim_vs_input_snr.png",

        higher_is_better=True
    )


# ============================================================
# 11. SAVE EVALUATION INFORMATION
# ============================================================

def save_evaluation_info(
    model,
    test_dataset,
    elapsed_time,
    sample_count
):

    output_path = os.path.join(
        RESULT_DIR,
        "evaluation_info.txt"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "WaPa-Net Evaluation Information\n"
        )

        f.write(
            "=" * 50 + "\n"
        )

        f.write(
            f"Model: WaPa-Net\n"
        )

        f.write(
            f"Checkpoint: {CHECKPOINT_PATH}\n"
        )

        f.write(
            f"Device: {DEVICE}\n"
        )

        f.write(
            f"Batch size: {BATCH_SIZE}\n"
        )

        f.write(
            f"Test samples: {sample_count}\n"
        )

        f.write(
            f"Number of conditions: "
            f"{test_dataset.n_conditions}\n"
        )

        f.write(
            f"Elapsed time: "
            f"{elapsed_time / 60:.2f} minutes\n"
        )

        f.write(
            f"Model parameters: "
            f"{sum(p.numel() for p in model.parameters()):,}\n"
        )

        f.write(
            "\nMetrics:\n"
        )

        f.write(
            "- Delta SNR\n"
        )

        f.write(
            "- RMSE\n"
        )

        f.write(
            "- PRD\n"
        )

        f.write(
            "- SSIM\n"
        )

    print(
        f"Saved: {output_path}"
    )


# ============================================================
# 12. MAIN
# ============================================================

def main():

    print("\n")

    print("=" * 70)

    print(
        "WaPa-Net ECG DENOISING EVALUATION"
    )

    print("=" * 70)

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = load_model()

    # --------------------------------------------------------
    # Load test dataset
    # --------------------------------------------------------

    test_dataset, test_loader = (
        load_test_dataset()
    )

    # --------------------------------------------------------
    # Evaluate
    # --------------------------------------------------------

    try:

        sample_metrics, elapsed_time = (
            evaluate_model(
                model,
                test_dataset,
                test_loader
            )
        )

    finally:

        # Flush cached WPD data
        if hasattr(
            test_dataset,
            "flush_cache"
        ):

            test_dataset.flush_cache()

            print(
                "WPD evaluation cache flushed."
            )

    # --------------------------------------------------------
    # Save sample metrics
    # --------------------------------------------------------

    sample_df = (
        save_sample_metrics(
            sample_metrics
        )
    )

    # --------------------------------------------------------
    # Summary by condition
    # --------------------------------------------------------

    summary_df = (
        create_summary_by_condition(
            sample_df
        )
    )

    # --------------------------------------------------------
    # Overall summary
    # --------------------------------------------------------

    overall_df = (
        create_overall_summary(
            sample_df
        )
    )

    # --------------------------------------------------------
    # Generate four metric plots
    # --------------------------------------------------------

    generate_metric_plots(
        summary_df
    )

    # --------------------------------------------------------
    # Save evaluation information
    # --------------------------------------------------------

    save_evaluation_info(

        model=model,

        test_dataset=test_dataset,

        elapsed_time=elapsed_time,

        sample_count=len(sample_df)
    )

    # --------------------------------------------------------
    # Final
    # --------------------------------------------------------

    print("\n")

    print("=" * 70)

    print(
        "ALL EVALUATION TASKS COMPLETED"
    )

    print("=" * 70)

    print(
        f"\nResults directory: {RESULT_DIR}"
    )

    print(
        "\nGenerated files:"
    )

    print(
        "1. metrics/sample_metrics.csv"
    )

    print(
        "2. metrics/summary_by_condition.csv"
    )

    print(
        "3. metrics/overall_summary.csv"
    )

    print(
        "4. plots/delta_snr_vs_input_snr.png"
    )

    print(
        "5. plots/rmse_vs_input_snr.png"
    )

    print(
        "6. plots/prd_vs_input_snr.png"
    )

    print(
        "7. plots/ssim_vs_input_snr.png"
    )

    print(
        "8. evaluation_info.txt"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()