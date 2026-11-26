"""Tự động xuất bộ 3 biểu đồ chuẩn HPC Lab (300 DPI) cho Báo cáo cuối kỳ:
    1. amdahl_speedup.png: Speedup thực nghiệm vs. Lý thuyết Amdahl vs. Tuyến tính lý tưởng
    2. parallel_efficiency.png: Hiệu suất song song E_p (%) & Phân rã thời gian I/O vs. ALS
    3. data_scalability.png: Thời gian thực thi & Thông lượng (Throughput) theo quy mô dữ liệu

Phụ trách: Nguyễn Thanh Lộc (HPC Benchmarking & Lead Report)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.benchmarks.mock_data import ensure_mock_outputs
from src.common.config import PROJECT_ROOT, load_config


def plot_benchmark_results(env: str = "dev") -> None:
    """Đọc benchmark_results.csv và xuất 3 biểu đồ PNG (300 DPI) vào reports/figures/."""
    cfg = load_config(env)
    csv_path = PROJECT_ROOT / cfg["paths"]["benchmark_csv"]
    figures_dir = PROJECT_ROOT / cfg["paths"]["figures_dir"]
    figures_dir.mkdir(parents=True, exist_ok=True)

    if not csv_path.exists():
        print("[PLOT] Chưa có benchmark_results.csv, tự động khởi tạo dữ liệu mẫu Tuần 2...")
        ensure_mock_outputs(env)

    df = pd.read_csv(csv_path)

    # -------------------------------------------------------------------------
    # BIỂU ĐỒ 1: ĐỊNH LUẬT AMDAHL - SPEEDUP THEO SỐ CORES
    # -------------------------------------------------------------------------
    speedup_df = df[df["benchmark_type"] == "speedup"].copy()
    if not speedup_df.empty:
        speedup_df["cores"] = speedup_df["cores"].astype(int)
        speedup_df = speedup_df.sort_values("cores")

        cores = speedup_df["cores"].to_numpy()
        actual_speedup = speedup_df["speedup"].to_numpy()
        seq_s = float(speedup_df["seq_fraction_est"].mean()) if "seq_fraction_est" in speedup_df else 0.14

        p_smooth = np.linspace(1, max(cores), 100)
        amdahl_curve = 1.0 / (seq_s + (1.0 - seq_s) / p_smooth)

        fig, ax = plt.subplots(figsize=(8, 5.2))
        ax.plot(p_smooth, p_smooth, linestyle=":", color="#7f7f7f", linewidth=1.8, label="Tuyến tính lý tưởng ($S_p = p$)")
        ax.plot(
            p_smooth,
            amdahl_curve,
            linestyle="--",
            color="#d95f02",
            linewidth=2.2,
            label=f"Lý thuyết Amdahl ($s \\approx {seq_s * 100:.1f}$% tuần tự)",
        )
        ax.plot(
            cores,
            actual_speedup,
            marker="o",
            markersize=8,
            color="#1f78b4",
            linewidth=2.5,
            label="Thực nghiệm Spark MLlib ALS",
        )

        for c, sp in zip(cores, actual_speedup):
            ax.annotate(
                f"{sp:.2f}x",
                xy=(c, sp),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=9.5,
                fontweight="bold",
                color="#1f78b4",
            )

        ax.set_title("Kiểm chứng Định luật Amdahl: Tăng tốc (Speedup) theo Số nhân CPU", fontsize=12, fontweight="bold")
        ax.set_xlabel("Số nhân xử lý (Cores - $p$)", fontsize=11)
        ax.set_ylabel("Hệ số tăng tốc Speedup ($S_p = T_1 / T_p$)", fontsize=11)
        ax.set_xticks(cores)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="upper left", frameon=True)

        out_speedup = figures_dir / "amdahl_speedup.png"
        fig.savefig(out_speedup, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[PLOT] 1/3 Đã lưu biểu đồ Speedup tại: {out_speedup}")

        # ---------------------------------------------------------------------
        # BIỂU ĐỒ 2: HIỆU SUẤT SONG SONG (EFFICIENCY) & PHÂN RÃ THỜI GIAN
        # ---------------------------------------------------------------------
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

        # Trái: Phân rã thời gian I/O (tuần tự) vs ALS (song song)
        x_labels = [f"{c} Core" if c == 1 else f"{c} Cores" for c in cores]
        io_times = speedup_df["io_time_sec"].to_numpy() if "io_time_sec" in speedup_df else np.zeros_like(cores)
        als_times = speedup_df["als_train_sec"].to_numpy()

        ax1.bar(x_labels, io_times, label="Đọc Parquet & Cache I/O (Tuần tự)", color="#fc8d62", width=0.5)
        ax1.bar(x_labels, als_times, bottom=io_times, label="Huấn luyện Spark ALS (Song song)", color="#66c2a5", width=0.5)
        ax1.set_title("Phân rã Thời gian Thực thi theo Số Cores", fontsize=11, fontweight="bold")
        ax1.set_ylabel("Thời gian thực thi (giây)")
        ax1.grid(axis="y", linestyle="--", alpha=0.5)
        ax1.legend(loc="upper right", fontsize=9)

        # Phải: Hiệu suất song song E_p = S_p / p (%)
        eff_pct = speedup_df["efficiency"].to_numpy() * 100.0
        bars = ax2.bar(x_labels, eff_pct, color="#377eb8", width=0.5)
        ax2.axhline(100.0, linestyle="--", color="gray", linewidth=1.2, label="Lý tưởng (100%)")
        for bar, val in zip(bars, eff_pct):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 2,
                f"{val:.1f}%",
                ha="center",
                fontsize=9.5,
                fontweight="bold",
            )
        ax2.set_ylim(0, 115)
        ax2.set_title("Hiệu suất Song song ($E_p = S_p / p$)", fontsize=11, fontweight="bold")
        ax2.set_ylabel("Hiệu suất (%)")
        ax2.grid(axis="y", linestyle="--", alpha=0.5)
        ax2.legend(loc="upper right", fontsize=9)

        fig.suptitle("Phân tích Chi phí Giao tiếp (Shuffle Overhead) & Hiệu suất Phân tán", fontsize=12.5, fontweight="bold")
        fig.tight_layout()
        out_eff = figures_dir / "parallel_efficiency.png"
        fig.savefig(out_eff, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[PLOT] 2/3 Đã lưu biểu đồ Efficiency tại: {out_eff}")

    # -------------------------------------------------------------------------
    # BIỂU ĐỒ 3: DATA SCALABILITY (MỞ RỘNG THEO QUY MÔ DỮ LIỆU 5% -> 100%)
    # -------------------------------------------------------------------------
    scaling_df = df[df["benchmark_type"] == "scaling"].copy()
    if not scaling_df.empty:
        scaling_df["sample_pct"] = scaling_df["sample_fraction"].astype(float) * 100.0
        scaling_df = scaling_df.sort_values("sample_pct")

        pcts = scaling_df["sample_pct"].to_numpy()
        total_sec = scaling_df["total_sec"].to_numpy()
        throughput = (
            scaling_df["throughput_rec_per_sec"].to_numpy() / 1000.0
            if "throughput_rec_per_sec" in scaling_df
            else np.zeros_like(pcts)
        )

        fig, ax1 = plt.subplots(figsize=(8, 5.0))
        color_time = "#e41a1c"
        color_tp = "#4daf4a"

        ax1.plot(pcts, total_sec, marker="s", markersize=8, color=color_time, linewidth=2.5, label="Tổng thời gian thực thi (s)")
        for x, y in zip(pcts, total_sec):
            ax1.annotate(f"{y:.1f}s", xy=(x, y), xytext=(0, 8), textcoords="offset points", ha="center", color=color_time, fontweight="bold")

        ax1.set_xlabel("Quy mô dữ liệu (% của 32.000.204 bản ghi MovieLens)", fontsize=11)
        ax1.set_ylabel("Thời gian thực thi (giây)", color=color_time, fontsize=11)
        ax1.tick_params(axis="y", labelcolor=color_time)
        ax1.set_ylim(0, max(total_sec) * 1.15)
        ax1.set_xticks(pcts)
        ax1.set_xticklabels([f"{int(p)}%\n({p * 0.32:.1f}M)" for p in pcts])
        ax1.grid(True, linestyle="--", alpha=0.5)

        lines1, labels1 = ax1.get_legend_handles_labels()
        if throughput.max() > 0:
            ax2 = ax1.twinx()
            ax2.plot(pcts, throughput, marker="^", markersize=7, linestyle="--", color=color_tp, linewidth=2.0, label="Thông lượng (Nghìn bản ghi/s)")
            ax2.set_ylabel("Thông lượng xử lý (Nghìn ratings / giây)", color=color_tp, fontsize=11)
            ax2.tick_params(axis="y", labelcolor=color_tp)
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True)
        else:
            ax1.legend(loc="upper left", frameon=True)

        ax1.set_title("Khả năng Mở rộng theo Quy mô Dữ liệu (Data Scalability)", fontsize=12, fontweight="bold")
        out_scaling = figures_dir / "data_scalability.png"
        fig.savefig(out_scaling, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[PLOT] 3/3 Đã lưu biểu đồ Data Scalability tại: {out_scaling}")


if __name__ == "__main__":
    plot_benchmark_results("dev")
