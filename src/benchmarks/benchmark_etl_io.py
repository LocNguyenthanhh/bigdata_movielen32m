"""Thực nghiệm E0: So sánh I/O, dung lượng lưu trữ & tiêu thụ RAM (CSV vs Parquet vs Pandas).

Mục tiêu: Cung cấp bằng chứng định lượng cho Bài toán 1 (tràn RAM/nghẽn I/O đơn luồng
so với Apache Spark + Apache Parquet phân hoạch theo năm).
- An toàn với máy RAM hạn chế: chỉ đo Pandas trên tập con giới hạn (1M và 5M dòng qua `nrows`
  kèm `tracemalloc`) và ngoại suy tuyến tính cho 32M dòng để tránh làm treo máy.

Phụ trách: Nguyễn Thanh Lộc (HPC Benchmarking & Lead Report)
"""

import argparse
import json
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List
import pandas as pd

from src.common.config import PROJECT_ROOT, load_config


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _measure_pandas_bounded(csv_path: Path, row_limits: List[int]) -> List[Dict[str, Any]]:
    """Đo thời gian đọc + groupby và đỉnh RAM (tracemalloc) trên Pandas với số dòng giới hạn."""
    records = []
    for n_rows in row_limits:
        tracemalloc.start()
        t0 = time.perf_counter()
        df = pd.read_csv(csv_path, nrows=n_rows)
        _ = df.groupby("movieId")["rating"].agg(["count", "mean"])
        elapsed = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        records.append({
            "rows": int(len(df)),
            "elapsed_sec": round(elapsed, 3),
            "peak_ram_mb": round(peak_bytes / (1024 * 1024), 2),
        })
        del df
    return records


def run_io_benchmark(env: str = "dev") -> Dict[str, Any]:
    """Chạy bài đo E0 (CSV vs Parquet vs Partition Pruning vs Pandas) và lưu JSON."""
    from pyspark.sql import functions as F
    from src.common.spark_session import get_spark_session
    from src.etl.csv_to_parquet import RATINGS_SCHEMA

    cfg = load_config(env)
    raw_csv = PROJECT_ROOT / cfg["paths"]["raw_dir"] / cfg["dataset"]["extracted_folder"] / "ratings.csv"
    ratings_parquet = PROJECT_ROOT / cfg["paths"]["ratings_parquet"]
    out_json = PROJECT_ROOT / cfg["paths"].get("io_benchmark_json", "data/output/io_benchmark.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)

    if not raw_csv.exists() or not ratings_parquet.exists():
        raise FileNotFoundError(
            f"Cần có {raw_csv} và {ratings_parquet} để chạy E0 I/O benchmark."
        )

    csv_mb = round(_dir_size_bytes(raw_csv) / (1024 * 1024), 2)
    parquet_mb = round(_dir_size_bytes(ratings_parquet) / (1024 * 1024), 2)

    spark = get_spark_session(cfg, app_name_override="Benchmark-E0-IO", force_new=True)
    try:
        t0 = time.perf_counter()
        csv_count = spark.read.csv(str(raw_csv), header=True, schema=RATINGS_SCHEMA).count()
        spark_csv_sec = time.perf_counter() - t0

        t0 = time.perf_counter()
        pq_df = spark.read.parquet(str(ratings_parquet))
        pq_count = pq_df.count()
        spark_pq_sec = time.perf_counter() - t0

        # Kiểm tra Partition Pruning theo 1 năm (ưu tiên 2020 hoặc năm lớn nhất hiện có)
        years = [r["year"] for r in pq_df.select("year").distinct().collect() if r["year"] is not None]
        target_year = 2020 if 2020 in years else (max(years) if years else 2020)

        t0 = time.perf_counter()
        pruned_count = pq_df.filter(F.col("year") == target_year).count()
        spark_pruned_sec = time.perf_counter() - t0
    finally:
        spark.stop()

    pandas_bounded = _measure_pandas_bounded(raw_csv, [1_000_000, 5_000_000])
    last_pd = pandas_bounded[-1]
    mb_per_million = last_pd["peak_ram_mb"] / max(last_pd["rows"] / 1_000_000, 1e-6)
    extrapolated_32m_mb = round(mb_per_million * 32.0, 2)

    result = {
        "environment": env,
        "csv_size_mb": csv_mb,
        "parquet_size_mb": parquet_mb,
        "compression_ratio": round(csv_mb / parquet_mb, 3) if parquet_mb > 0 else 0.0,
        "spark_csv_full_scan_rows": int(csv_count),
        "spark_csv_full_scan_sec": round(spark_csv_sec, 3),
        "spark_parquet_full_scan_rows": int(pq_count),
        "spark_parquet_full_scan_sec": round(spark_pq_sec, 3),
        "spark_parquet_pruned_year": int(target_year),
        "spark_parquet_pruned_rows": int(pruned_count),
        "spark_parquet_pruned_sec": round(spark_pruned_sec, 3),
        "pandas_bounded_samples": pandas_bounded,
        "pandas_extrapolated_32m_peak_ram_mb": extrapolated_32m_mb,
    }

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[E0 I/O] Đã lưu kết quả benchmark I/O tại {out_json}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="E0 I/O Benchmark (CSV vs Parquet vs Pandas)")
    parser.add_argument("--env", default="dev", choices=["dev", "prod"])
    args = parser.parse_args()
    run_io_benchmark(env=args.env)
