"""Tự động xuất bộ 3 biểu đồ chuẩn HPC Lab (300 DPI) cho Báo cáo cuối kỳ:
    1. amdahl_speedup.png: Speedup thực nghiệm (± std) vs. Amdahl lý thuyết vs. Tuyến tính lý tưởng
    2. parallel_efficiency.png: Phân rã thời gian I/O vs ALS & Hiệu suất E_p (%) + Chỉ số Karp-Flatt e(p)
    3. data_scalability.png: Thời gian thực thi (± std) & Thông lượng (Throughput) theo quy mô dữ liệu

Quy tắc bảo toàn tính trung thực khoa học:
    - Mặc định KHÔNG tự ý sinh dữ liệu giả lập khi thiếu `benchmark_results.csv`.
    - Chỉ vẽ từ dữ liệu giả lập khi truyền cờ `--mock` rõ ràng, và đóng dấu watermark
      cảnh báo trên tất cả các hình ảnh sinh ra ở chế độ mock.

Phụ trách: Nguyễn Thanh Lộc (HPC Benchmarking & Lead Report)
"""

import argparse
import sys
import tempfile
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.benchmarks.metrics_math import _is_truthy_mock, estimate_sequential_fraction
from src.common.config import PROJECT_ROOT, load_config

MOCK_WATERMARK = "DỮ LIỆU MÔ PHỎNG (MOCK) — KHÔNG DÙNG CHO BÁO CÁO CHÍNH THỨC"


def _apply_watermark(fig: plt.Figure, is_mock: bool) -> None:
    if is_mock:
        fig.text(
            0.5,
            0.5,
            MOCK_WATERMARK,
            fontsize=13,
            color="red",
            alpha=0.28,
            ha="center",
            va="center",
            rotation=20,
            fontweight="bold",
        )


def _pick_col(df: pd.DataFrame, primary: str, fallback: str, default: float = 0.0) -> np.ndarray:
    if primary in df.columns:
        return pd.to_numeric(df[primary], errors="coerce").fillna(default).to_numpy()
    if fallback in df.columns:
        return pd.to_numeric(df[fallback], errors="coerce").fillna(default).to_numpy()
    return np.full(len(df), default, dtype=float)


def plot_benchmark_results(
    env: str = "dev",
    use_mock: bool = False,
    out_dir: Optional[Path] = None,
    csv_path_override: Optional[Path] = None,
) -> int:
    """Đọc benchmark_results.csv và xuất 3 biểu đồ PNG (300 DPI). Trả về 0 nếu thành công, 1 nếu từ chối/thiếu."""
    cfg = load_config(env)
    figures_dir = Path(out_dir) if out_dir is not None else (PROJECT_ROOT / cfg["paths"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    if csv_path_override is not None:
        csv_path = Path(csv_path_override)
    elif use_mock:
        from src.benchmarks.mock_data import ensure_mock_outputs
        mock_root = Path(tempfile.mkdtemp(prefix="ml32m_mock_"))
        ensure_mock_outputs(env=env, base_dir=mock_root)
        csv_path = mock_root / cfg["paths"]["benchmark_csv"]
    else:
        csv_path = PROJECT_ROOT / cfg["paths"]["benchmark_csv"]

    if not csv_path.exists():
        print(
            f"[ERROR] Không tìm thấy tệp số liệu thật: {csv_path}.\n"
            "Hãy chạy `python -m src.benchmarks.benchmark_speedup` và "
            "`python -m src.benchmarks.benchmark_scaling` trước, hoặc truyền cờ `--mock` để xem thử."
        )
        return 1

    df = pd.read_csv(csv_path)
    has_mock_rows = "is_mock" in df.columns and df["is_mock"].apply(_is_truthy_mock).any()
    all_mock = "is_mock" in df.columns and df["is_mock"].apply(_is_truthy_mock).all()

    if all_mock and not use_mock:
        print(
            f"[ERROR] Tệp {csv_path} chỉ chứa dữ liệu mô phỏng (is_mock=True). "
            "Từ chối ghi đè biểu đồ báo cáo chính thức. Truyền `--mock` nếu chỉ muốn vẽ xem thử."
        )
        return 1

    if has_mock_rows and not use_mock:
        df = df[~df["is_mock"].apply(_is_truthy_mock)].copy()

    watermark_active = use_mock or all_mock

    # -------------------------------------------------------------------------
    # BIỂU ĐỒ 1: ĐỊNH LUẬT AMDAHL - SPEEDUP THEO SỐ CORES
    # -------------------------------------------------------------------------
    speedup_df = df[df["benchmark_type"] == "speedup"].copy()
    if not speedup_df.empty:
        speedup_df["cores"] = speedup_df["cores"].astype(int)
        speedup_df = speedup_df.sort_values("cores")

        cores = speedup_df["cores"].to_numpy()
        actual_speedup = pd.to_numeric(speedup_df["speedup"], errors="coerce").to_numpy()
        speedup_std = _pick_col(speedup_df, "speedup_std", "speedup_std", 0.0)

        if "karp_flatt_e" in speedup_df.columns:
            kf_vals = pd.to_numeric(speedup_df["karp_flatt_e"], errors="coerce").dropna()
            kf_positive = kf_vals[kf_vals >= 0.0]
            seq_s = float(kf_positive.mean()) if not kf_positive.empty else 0.0
        else:
            kf_list = [
                estimate_sequential_fraction(float(sp), int(c))
                for c, sp in zip(cores, actual_speedup)
                if c > 1
            ]
            valid_kf = [v for v in kf_list if v is not None and v >= 0.0]
            seq_s = float(sum(valid_kf) / len(valid_kf)) if valid_kf else 0.0

        p_smooth = np.linspace(1, max(cores), 100)
        amdahl_curve = 1.0 / (seq_s + (1.0 - seq_s) / p_smooth)

        fig, ax = plt.subplots(figsize=(8.2, 5.2))
        ax.plot(p_smooth, p_smooth, linestyle=":", color="#7f7f7f", linewidth=1.8, label="Tuyến tính lý tưởng ($S_p = p$)")
        ax.plot(
            p_smooth,
            amdahl_curve,
            linestyle="--",
            color="#d95f02",
            linewidth=2.2,
            label=f"Lý thuyết Amdahl ($f \\approx {seq_s * 100:.1f}$% tuần tự)",
        )
        if np.any(speedup_std > 0):
            yerr_low = np.minimum(speedup_std, actual_speedup)
            ax.errorbar(
                cores,
                actual_speedup,
                yerr=[yerr_low, speedup_std],
                marker="o",
                markersize=8,
                capsize=4,
                elinewidth=1.4,
                color="#1f78b4",
                linewidth=2.5,
                label="Thực nghiệm Spark MLlib ALS (± std)",
            )
        else:
            ax.plot(
                cores,
                actual_speedup,
                marker="o",
                markersize=8,
                color="#1f78b4",
                linewidth=2.5,
                label="Thực nghiệm Spark MLlib ALS",
            )

        max_core = int(np.max(cores))
        for c, sp in zip(cores, actual_speedup):
            xytext = (-18, 8) if len(cores) > 1 and int(c) == max_core else (0, 9)
            ax.annotate(
                f"{sp:.2f}x",
                xy=(c, sp),
                xytext=xytext,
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
        ax.set_ylim(0, max(float(max_core), float(np.max(actual_speedup + speedup_std))) * 1.12)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="upper left", frameon=True)
        _apply_watermark(fig, watermark_active)

        out_speedup = figures_dir / "amdahl_speedup.png"
        fig.savefig(out_speedup, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[PLOT] 1/3 Đã lưu biểu đồ Speedup tại: {out_speedup}")

        # ---------------------------------------------------------------------
        # BIỂU ĐỒ 2: PHÂN RÃ THỜI GIAN & HIỆU SUẤT SONG SONG + KARP-FLATT
        # ---------------------------------------------------------------------
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0))

        x_labels = [f"{c} Core" if c == 1 else f"{c} Cores" for c in cores]
        io_times = _pick_col(speedup_df, "io_time_mean", "io_time_sec", 0.0)
        als_times = _pick_col(speedup_df, "als_train_mean", "als_train_sec", 0.0)

        ax1.bar(x_labels, io_times, label="Đọc Parquet & Cache I/O (Tuần tự)", color="#fc8d62", width=0.5)
        ax1.bar(x_labels, als_times, bottom=io_times, label="Huấn luyện Spark ALS (Song song)", color="#66c2a5", width=0.5)
        ax1.set_title("Phân rã Thời gian Thực thi theo Số Cores", fontsize=11, fontweight="bold")
        ax1.set_ylabel("Thời gian thực thi (giây)")
        ax1.grid(axis="y", linestyle="--", alpha=0.5)
        ax1.legend(loc="upper right", fontsize=9)

        eff_pct = pd.to_numeric(speedup_df["efficiency"], errors="coerce").to_numpy() * 100.0
        bars = ax2.bar(x_labels, eff_pct, color="#377eb8", width=0.5, label="Hiệu suất $E_p$ (%)")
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
        ax2.set_ylim(0, 118)
        ax2.set_title("Hiệu suất Song song ($E_p$) & Chỉ số Karp-Flatt ($e$)", fontsize=11, fontweight="bold")
        ax2.set_ylabel("Hiệu suất (%)")
        ax2.grid(axis="y", linestyle="--", alpha=0.5)

        if "karp_flatt_e" in speedup_df.columns:
            kf_series = pd.to_numeric(speedup_df["karp_flatt_e"], errors="coerce").to_numpy() * 100.0
            valid_mask = ~np.isnan(kf_series)
            if valid_mask.any():
                ax2_r = ax2.twinx()
                x_idx = np.arange(len(x_labels))[valid_mask]
                ax2_r.plot(
                    x_idx,
                    kf_series[valid_mask],
                    marker="D",
                    color="#e41a1c",
                    linewidth=2.0,
                    label="Karp-Flatt $e(p)$ (%)",
                )
                ax2_r.set_ylabel("Tỷ lệ tuần tự ước lượng $e(p)$ (%)", color="#e41a1c")
                ax2_r.tick_params(axis="y", labelcolor="#e41a1c")
                ax2_r.set_ylim(0, max(35.0, float(np.nanmax(kf_series)) * 1.4))

        ax2.legend(loc="upper right", fontsize=8.5)
        fig.suptitle("Phân tích Chi phí Giao tiếp (Shuffle Overhead) & Hiệu suất Phân tán", fontsize=12.5, fontweight="bold")
        fig.tight_layout()
        _apply_watermark(fig, watermark_active)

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
        total_sec = pd.to_numeric(scaling_df["total_sec"], errors="coerce").to_numpy()
        total_std = _pick_col(scaling_df, "total_sec_std", "total_sec_std", 0.0)
        throughput = _pick_col(scaling_df, "throughput_rec_per_sec", "throughput_rec_per_sec", 0.0) / 1000.0

        fig, ax1 = plt.subplots(figsize=(8.2, 5.0))
        color_time = "#e41a1c"
        color_tp = "#4daf4a"

        if np.any(total_std > 0):
            yerr_low = np.minimum(total_std, total_sec)
            ax1.errorbar(
                pcts,
                total_sec,
                yerr=[yerr_low, total_std],
                marker="s",
                markersize=8,
                capsize=4,
                elinewidth=1.4,
                color=color_time,
                linewidth=2.5,
                label="Tổng thời gian thực thi (s ± std)",
            )
        else:
            ax1.plot(pcts, total_sec, marker="s", markersize=8, color=color_time, linewidth=2.5, label="Tổng thời gian thực thi (s)")

        max_pct = float(np.max(pcts))
        for x, y in zip(pcts, total_sec):
            xytext = (-24, 6) if len(pcts) > 1 and float(x) == max_pct else (0, 9)
            ax1.annotate(f"{y:.1f}s", xy=(x, y), xytext=xytext, textcoords="offset points", ha="center", color=color_time, fontweight="bold")

        ax1.set_xlabel("Quy mô dữ liệu (% của 32.000.204 bản ghi MovieLens)", fontsize=11)
        ax1.set_ylabel("Thời gian thực thi (giây)", color=color_time, fontsize=11)
        ax1.tick_params(axis="y", labelcolor=color_time)
        ax1.set_ylim(0, max(float(np.max(total_sec + total_std)), float(np.max(total_sec))) * 1.12)
        ax1.set_xlim(0, 108)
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
        _apply_watermark(fig, watermark_active)

        out_scaling = figures_dir / "data_scalability.png"
        fig.savefig(out_scaling, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[PLOT] 3/3 Đã lưu biểu đồ Data Scalability tại: {out_scaling}")

    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Xuất biểu đồ HPC Benchmark (Amdahl & Data Scalability)")
    parser.add_argument("--env", default="dev", choices=["dev", "prod"])
    parser.add_argument("--mock", action="store_true", help="Vẽ biểu đồ xem thử từ dữ liệu mô phỏng (kèm watermark)")
    parser.add_argument("--out-dir", default=None, help="Thư mục đầu ra cho biểu đồ PNG")
    args = parser.parse_args()

    out_path = Path(args.out_dir) if args.out_dir else None
    sys.exit(plot_benchmark_results(env=args.env, use_mock=args.mock, out_dir=out_path))
