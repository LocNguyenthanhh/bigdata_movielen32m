"""Đo thời gian thực thi khi thay đổi số nhân xử lý (1, 2, 4, 8 cores) -> Kiểm chứng Định luật Amdahl.

Phụ trách: Nguyễn Thanh Lộc (HPC Benchmarking & Lead Report)
Công thức kiểm chứng:
    - Speedup thực nghiệm: S_p = T_1 / T_p
    - Efficiency (Hiệu suất): E_p = S_p / p
    - Tỷ lệ tuần tự thực nghiệm (Karp-Flatt metric): s = (1/S_p - 1/p) / (1 - 1/p)
    - Speedup lý thuyết Amdahl: S_Amdahl(p) = 1 / (s + (1 - s) / p)
"""

import csv
import time
from typing import List

from src.common.config import PROJECT_ROOT, load_config
from src.common.spark_session import get_spark_session
from src.ml.train_als import train_als_model


def estimate_sequential_fraction(speedup: float, cores: int) -> float:
    """Tính tỷ lệ tuần tự thực nghiệm (Karp-Flatt metric e) khi p > 1."""
    if cores <= 1 or speedup <= 0:
        return 0.0
    inv_s = 1.0 / speedup
    inv_p = 1.0 / cores
    seq = (inv_s - inv_p) / (1.0 - inv_p)
    return max(0.0, min(1.0, seq))


def amdahl_speedup(cores: int, seq_fraction: float) -> float:
    """Tính Speedup lý thuyết theo Định luật Amdahl với tỷ lệ tuần tự s."""
    if cores <= 1:
        return 1.0
    return 1.0 / (seq_fraction + (1.0 - seq_fraction) / cores)


def run_speedup_benchmark(cores_list: List[int] = None, env: str = "dev") -> None:
    """Chạy benchmark theo số Cores và ghi kết quả Speedup / Efficiency / Amdahl vào CSV."""
    cores_to_test = cores_list or [1, 2, 4]
    cfg = load_config(env)
    ratings_path = str(PROJECT_ROOT / cfg["paths"]["ratings_parquet"])
    csv_path = PROJECT_ROOT / cfg["paths"]["benchmark_csv"]
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    sample_fraction = float(cfg.get("data", {}).get("sample_fraction", 0.05))
    seed = int(cfg["project"]["seed"])

    raw_results = []
    t1 = None

    for cores in cores_to_test:
        spark = get_spark_session(
            cfg,
            master_override=f"local[{cores}]",
            app_name_override=f"Benchmark-Speedup-Cores-{cores}",
        )

        # Bước 1: Đo thời gian I/O đọc Parquet & lấy mẫu vào bộ nhớ
        io_start = time.perf_counter()
        df = spark.read.parquet(ratings_path)
        if sample_fraction < 1.0:
            df = df.sample(withReplacement=False, fraction=sample_fraction, seed=seed)
        df = df.cache()
        num_records = df.count()
        io_time = time.perf_counter() - io_start

        # Bước 2: Đo thời gian huấn luyện song song Spark ALS
        _, train_time = train_als_model(df, env=env)
        total_time = io_time + train_time

        df.unpersist()
        spark.stop()

        if t1 is None:
            t1 = total_time
        speedup = t1 / total_time if total_time > 0 else 1.0
        efficiency = speedup / cores
        seq_est = estimate_sequential_fraction(speedup, cores)
        throughput = int(num_records / total_time) if total_time > 0 else 0

        raw_results.append({
            "benchmark_type": "speedup",
            "cores": cores,
            "sample_fraction": sample_fraction,
            "num_records": num_records,
            "io_time_sec": round(io_time, 2),
            "als_train_sec": round(train_time, 2),
            "total_sec": round(total_time, 2),
            "speedup": round(speedup, 3),
            "efficiency": round(efficiency, 3),
            "seq_fraction_est": round(seq_est, 4),
            "amdahl_theoretical": 1.0,
            "throughput_rec_per_sec": throughput,
        })
        print(
            f"[SPEEDUP] Cores={cores} | I/O={io_time:.2f}s | ALS={train_time:.2f}s "
            f"| Total={total_time:.2f}s | S_p={speedup:.2f}x | E_p={efficiency:.1%}"
        )

    # Tính trung bình tỷ lệ tuần tự s từ các lần chạy p > 1 để suy ra đường lý thuyết Amdahl
    non_unit_seq = [r["seq_fraction_est"] for r in raw_results if r["cores"] > 1 and r["seq_fraction_est"] > 0]
    avg_seq = sum(non_unit_seq) / len(non_unit_seq) if non_unit_seq else 0.14
    for r in raw_results:
        if r["cores"] == 1:
            r["seq_fraction_est"] = round(avg_seq, 4)
        r["amdahl_theoretical"] = round(amdahl_speedup(r["cores"], avg_seq), 3)

    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw_results[0].keys()))
        if write_header:
            writer.writeheader()
        writer.writerows(raw_results)


if __name__ == "__main__":
    run_speedup_benchmark()
