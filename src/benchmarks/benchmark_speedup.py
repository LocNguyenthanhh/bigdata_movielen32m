"""Đo thời gian thực thi khi thay đổi số nhân xử lý (1, 2, 4 cores) -> Kiểm chứng Định luật Amdahl.

Cải tiến chuẩn HPC:
    - Cô lập SparkSession cho từng `local[p]` (`force_new=True`) và kiểm tra `defaultParallelism`.
    - Lấy mẫu bằng hàm băm tất định (deterministic hash filter) để mọi cấu hình p xử lý đúng cùng tập bản ghi.
    - Chạy warm-up JVM/JIT + đo lặp nhiều lần (mặc định 1 warm-up + 3 repeats), tính Mean ± Std.
    - Tính chỉ số Karp-Flatt, đường lý thuyết Amdahl và Gustafson; ghi bằng `upsert_benchmark_rows`.

Phụ trách: Nguyễn Thanh Lộc (HPC Benchmarking & Lead Report)
"""

import argparse
import math
import statistics
import time
from typing import List, Optional

from pyspark.sql import functions as F

from src.benchmarks.metrics_math import (
    amdahl_speedup,
    estimate_sequential_fraction,
    gustafson_speedup,
    upsert_benchmark_rows,
)
from src.common.config import PROJECT_ROOT, load_config
from src.common.spark_session import get_spark_session
from src.ml.train_als import train_als_model


def _deterministic_sample(df, sample_fraction: float, seed: int, buckets: int):
    """Lấy mẫu tất định theo hash (user_id, movie_id, timestamp) độc lập với số partition."""
    if sample_fraction >= 1.0:
        return df
    threshold = max(1, int(round(sample_fraction * buckets)))
    return df.filter(
        F.pmod(F.abs(F.hash("user_id", "movie_id", "timestamp", F.lit(seed))), F.lit(buckets)) < threshold
    )


def run_speedup_benchmark(
    cores_list: Optional[List[int]] = None,
    env: str = "dev",
    repeats: Optional[int] = None,
    warmup_runs: Optional[int] = None,
) -> None:
    """Chạy benchmark theo số Cores và ghi kết quả Mean ± Std vào benchmark_results.csv."""
    cfg = load_config(env)
    bench_cfg = cfg.get("benchmark", {})
    cores_to_test = cores_list or [int(c) for c in bench_cfg.get("cores_list", [1, 2, 4])]
    n_repeats = int(repeats if repeats is not None else bench_cfg.get("repeats", 3))
    n_warmup = int(warmup_runs if warmup_runs is not None else bench_cfg.get("warmup_runs", 1))
    buckets = int(bench_cfg.get("deterministic_hash_buckets", 10000))

    ratings_path = str(PROJECT_ROOT / cfg["paths"]["ratings_parquet"])
    csv_path = PROJECT_ROOT / cfg["paths"]["benchmark_csv"]
    sample_fraction = float(cfg.get("data", {}).get("sample_fraction", 0.05))
    seed = int(cfg["project"]["seed"])

    raw_results = []
    t1_mean = None
    t1_std = 0.0

    for cores in cores_to_test:
        spark = get_spark_session(
            cfg,
            master_override=f"local[{cores}]",
            app_name_override=f"Benchmark-Speedup-Cores-{cores}",
            force_new=True,
        )
        try:
            actual_cores = int(spark.sparkContext.defaultParallelism)
            if actual_cores != cores:
                print(
                    f"[WARN] Yêu cầu local[{cores}] nhưng Spark defaultParallelism={actual_cores}."
                )

            io_runs: List[float] = []
            als_runs: List[float] = []
            total_runs: List[float] = []
            num_records = 0

            for run_idx in range(n_warmup + n_repeats):
                is_warmup = run_idx < n_warmup
                io_start = time.perf_counter()
                df = spark.read.parquet(ratings_path).select("user_id", "movie_id", "rating", "timestamp")
                df = _deterministic_sample(df, sample_fraction, seed, buckets).cache()
                num_records = int(df.count())
                io_time = time.perf_counter() - io_start

                _, train_time = train_als_model(df, env=env)
                total_time = io_time + train_time
                df.unpersist()

                tag = "WARMUP" if is_warmup else f"RUN {run_idx - n_warmup + 1}/{n_repeats}"
                print(
                    f"[SPEEDUP p={cores} | {tag}] n={num_records:,} | I/O={io_time:.2f}s "
                    f"| ALS={train_time:.2f}s | Total={total_time:.2f}s"
                )
                if not is_warmup:
                    io_runs.append(io_time)
                    als_runs.append(train_time)
                    total_runs.append(total_time)
        finally:
            spark.stop()

        io_mean = statistics.mean(io_runs)
        io_std = statistics.stdev(io_runs) if len(io_runs) > 1 else 0.0
        als_mean = statistics.mean(als_runs)
        als_std = statistics.stdev(als_runs) if len(als_runs) > 1 else 0.0
        total_mean = statistics.mean(total_runs)
        total_std = statistics.stdev(total_runs) if len(total_runs) > 1 else 0.0

        if t1_mean is None:
            t1_mean = total_mean
            t1_std = total_std

        speedup = t1_mean / total_mean if total_mean > 0 else 1.0
        if cores == 1 or t1_mean <= 0 or total_mean <= 0:
            speedup_std = 0.0
        else:
            rel_var = (t1_std / t1_mean) ** 2 + (total_std / total_mean) ** 2
            speedup_std = speedup * math.sqrt(rel_var)

        efficiency = speedup / cores
        kf_e = estimate_sequential_fraction(speedup, cores)
        throughput = int(num_records / total_mean) if total_mean > 0 else 0

        raw_results.append({
            "benchmark_type": "speedup",
            "cores": cores,
            "sample_fraction": sample_fraction,
            "num_records": num_records,
            "io_time_mean": round(io_mean, 3),
            "io_time_std": round(io_std, 3),
            "als_train_mean": round(als_mean, 3),
            "als_train_std": round(als_std, 3),
            "total_sec": round(total_mean, 3),
            "total_sec_std": round(total_std, 3),
            "speedup": round(speedup, 3),
            "speedup_std": round(speedup_std, 3),
            "efficiency": round(efficiency, 3),
            "karp_flatt_e": round(kf_e, 4) if kf_e is not None else None,
            "amdahl_theoretical": 1.0,
            "gustafson_theoretical": 1.0,
            "throughput_rec_per_sec": throughput,
            "repeats": n_repeats,
            "is_mock": False,
        })

    # Suy ra tỷ lệ tuần tự trung bình (trên các mức p > 1 hợp lệ) để dựng đường Amdahl & Gustafson
    valid_e = [
        r["karp_flatt_e"]
        for r in raw_results
        if r["cores"] > 1 and r["karp_flatt_e"] is not None and r["karp_flatt_e"] >= 0.0
    ]
    avg_seq = sum(valid_e) / len(valid_e) if valid_e else 0.0
    for r in raw_results:
        r["amdahl_theoretical"] = round(amdahl_speedup(r["cores"], avg_seq), 3)
        r["gustafson_theoretical"] = round(gustafson_speedup(r["cores"], avg_seq), 3)

    upsert_benchmark_rows(csv_path, "speedup", raw_results)
    print(f"[SPEEDUP] Đã lưu kết quả chuẩn hóa vào {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HPC Speedup Benchmark (Định luật Amdahl & Karp-Flatt)")
    parser.add_argument("--env", default="dev", choices=["dev", "prod"])
    parser.add_argument("--cores", default=None, help="Danh sách số nhân, vd: 1,2,4")
    parser.add_argument("--repeats", type=int, default=None, help="Số lần đo lặp lại sau warm-up")
    parser.add_argument("--warmup", type=int, default=None, help="Số lần chạy warm-up JVM")
    args = parser.parse_args()

    parsed_cores = [int(x.strip()) for x in args.cores.split(",")] if args.cores else None
    run_speedup_benchmark(cores_list=parsed_cores, env=args.env, repeats=args.repeats, warmup_runs=args.warmup)
