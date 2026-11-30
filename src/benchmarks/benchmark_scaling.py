"""Đo thời gian thực thi & thông lượng khi mở rộng kích thước dữ liệu (5%, 20%, 50%, 100%).

Cải tiến chuẩn HPC:
    - Cô lập SparkSession (`force_new=True`) và ghi đúng số nhân thực tế (`defaultParallelism`).
    - Lấy mẫu bằng hàm băm tất định (deterministic hash filter) nhất quán với benchmark Speedup.
    - Chạy warm-up + đo lặp nhiều lần, tính Mean ± Std và ghi qua `upsert_benchmark_rows`.

Phụ trách: Nguyễn Thanh Lộc (HPC Benchmarking & Lead Report)
"""

import argparse
import statistics
import time
from typing import List, Optional

from src.benchmarks.benchmark_speedup import _deterministic_sample
from src.benchmarks.metrics_math import upsert_benchmark_rows
from src.common.config import PROJECT_ROOT, load_config
from src.common.spark_session import get_spark_session
from src.ml.train_als import train_als_model


def run_scaling_benchmark(
    fractions: Optional[List[float]] = None,
    env: str = "prod",
    repeats: Optional[int] = None,
    warmup_runs: Optional[int] = None,
) -> None:
    """Đánh giá khả năng mở rộng theo quy mô dữ liệu (Data Scalability)."""
    cfg = load_config(env)
    bench_cfg = cfg.get("benchmark", {})
    fractions_to_test = fractions or [float(x) for x in bench_cfg.get("scaling_fractions", [0.05, 0.20, 0.50, 1.00])]
    n_repeats = int(repeats if repeats is not None else bench_cfg.get("repeats", 3))
    n_warmup = int(warmup_runs if warmup_runs is not None else bench_cfg.get("warmup_runs", 1))
    buckets = int(bench_cfg.get("deterministic_hash_buckets", 10000))

    ratings_path = str(PROJECT_ROOT / cfg["paths"]["ratings_parquet"])
    csv_path = PROJECT_ROOT / cfg["paths"]["benchmark_csv"]
    seed = int(cfg["project"]["seed"])

    spark = get_spark_session(cfg, app_name_override="Benchmark-Data-Scalability", force_new=True)
    results = []
    try:
        actual_cores = int(spark.sparkContext.defaultParallelism)
        full_df = spark.read.parquet(ratings_path).select("user_id", "movie_id", "rating", "timestamp")

        for frac in fractions_to_test:
            io_runs: List[float] = []
            als_runs: List[float] = []
            total_runs: List[float] = []
            num_records = 0

            for run_idx in range(n_warmup + n_repeats):
                is_warmup = run_idx < n_warmup
                io_start = time.perf_counter()
                sub_df = _deterministic_sample(full_df, frac, seed, buckets).cache()
                num_records = int(sub_df.count())
                io_time = time.perf_counter() - io_start

                _, train_time = train_als_model(sub_df, env=env)
                total_time = io_time + train_time
                sub_df.unpersist()

                tag = "WARMUP" if is_warmup else f"RUN {run_idx - n_warmup + 1}/{n_repeats}"
                print(
                    f"[SCALING {frac:.0%} | {tag}] n={num_records:,} | I/O={io_time:.2f}s "
                    f"| ALS={train_time:.2f}s | Total={total_time:.2f}s"
                )
                if not is_warmup:
                    io_runs.append(io_time)
                    als_runs.append(train_time)
                    total_runs.append(total_time)

            io_mean = statistics.mean(io_runs)
            io_std = statistics.stdev(io_runs) if len(io_runs) > 1 else 0.0
            als_mean = statistics.mean(als_runs)
            als_std = statistics.stdev(als_runs) if len(als_runs) > 1 else 0.0
            total_mean = statistics.mean(total_runs)
            total_std = statistics.stdev(total_runs) if len(total_runs) > 1 else 0.0
            throughput = int(num_records / total_mean) if total_mean > 0 else 0

            results.append({
                "benchmark_type": "scaling",
                "cores": actual_cores,
                "sample_fraction": frac,
                "num_records": num_records,
                "io_time_mean": round(io_mean, 3),
                "io_time_std": round(io_std, 3),
                "als_train_mean": round(als_mean, 3),
                "als_train_std": round(als_std, 3),
                "total_sec": round(total_mean, 3),
                "total_sec_std": round(total_std, 3),
                "speedup": None,
                "speedup_std": None,
                "efficiency": None,
                "karp_flatt_e": None,
                "amdahl_theoretical": None,
                "gustafson_theoretical": None,
                "throughput_rec_per_sec": throughput,
                "repeats": n_repeats,
                "is_mock": False,
            })
    finally:
        spark.stop()

    upsert_benchmark_rows(csv_path, "scaling", results)
    print(f"[SCALING] Đã lưu kết quả chuẩn hóa vào {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HPC Data Scalability Benchmark (5% -> 100%)")
    parser.add_argument("--env", default="prod", choices=["dev", "prod"])
    parser.add_argument("--fractions", default=None, help="Danh sách tỷ lệ mẫu, vd: 0.05,0.2,0.5,1.0")
    parser.add_argument("--repeats", type=int, default=None, help="Số lần đo lặp lại sau warm-up")
    parser.add_argument("--warmup", type=int, default=None, help="Số lần chạy warm-up JVM")
    args = parser.parse_args()

    parsed_fracs = [float(x.strip()) for x in args.fractions.split(",")] if args.fractions else None
    run_scaling_benchmark(fractions=parsed_fracs, env=args.env, repeats=args.repeats, warmup_runs=args.warmup)
