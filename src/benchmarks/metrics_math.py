"""Các hàm toán học thuần Python & tiện ích ghi CSV an toàn cho HPC Benchmark.

Tách riêng khỏi PySpark để hỗ trợ kiểm thử đơn vị (unit test) độc lập và đảm bảo
tính nhất quán cho:
    - Định luật Amdahl (Strong Scaling): S_Amdahl(p) = 1 / (f + (1 - f) / p)
    - Định luật Gustafson (Weak Scaling): S_Gustafson(p) = p - f * (p - 1)
    - Chỉ số Karp-Flatt (tỷ lệ tuần tự thực nghiệm): e(p) = (1/S_p - 1/p) / (1 - 1/p)
"""

from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd

BENCHMARK_COLUMNS = [
    "benchmark_type",
    "cores",
    "sample_fraction",
    "num_records",
    "io_time_mean",
    "io_time_std",
    "als_train_mean",
    "als_train_std",
    "total_sec",
    "total_sec_std",
    "speedup",
    "speedup_std",
    "efficiency",
    "karp_flatt_e",
    "amdahl_theoretical",
    "gustafson_theoretical",
    "throughput_rec_per_sec",
    "repeats",
    "is_mock",
]


def estimate_sequential_fraction(speedup: float, cores: int) -> Optional[float]:
    """Tính chỉ số Karp-Flatt e(p) = (1/S_p - 1/p) / (1 - 1/p) cho p > 1.

    Không ép cắt (clamp) về 0 khi giá trị âm để vẫn quan sát được hiệu ứng
    siêu tuyến tính (super-linear speedup do CPU cache). Trả về None nếu p <= 1 hoặc S_p <= 0.
    """
    if cores <= 1 or speedup <= 0:
        return None
    inv_s = 1.0 / float(speedup)
    inv_p = 1.0 / float(cores)
    return (inv_s - inv_p) / (1.0 - inv_p)


def amdahl_speedup(cores: int, seq_fraction: float) -> float:
    """Tính Speedup lý thuyết theo Định luật Amdahl với tỷ lệ tuần tự f in [0, 1]."""
    if cores <= 1:
        return 1.0
    f = max(0.0, min(1.0, float(seq_fraction)))
    return 1.0 / (f + (1.0 - f) / float(cores))


def gustafson_speedup(cores: int, seq_fraction: float) -> float:
    """Tính Scaled Speedup theo Định luật Gustafson (Weak Scaling): p - f * (p - 1)."""
    if cores <= 1:
        return 1.0
    f = max(0.0, min(1.0, float(seq_fraction)))
    return float(cores) - f * (float(cores) - 1.0)


def _is_truthy_mock(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return False
    return str(val).strip().lower() in {"true", "1", "yes"}


def upsert_benchmark_rows(
    csv_path: Path,
    benchmark_type: str,
    new_rows: List[Dict[str, Any]],
) -> None:
    """Cập nhật bảng benchmark_results.csv an toàn (tránh trùng lặp hoặc lẫn mock với số liệu thật).

    - Xóa toàn bộ các dòng cũ cùng `benchmark_type`.
    - Nếu `new_rows` là dữ liệu thật (`is_mock=False`), xóa luôn mọi dòng gắn cờ `is_mock=True`
      còn sót lại để báo cáo không bị trộn lẫn số liệu giả lập.
    - Ghi ra tệp tạm rồi đổi tên nguyên tử (atomic replace).
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame(new_rows)
    writing_real = not any(_is_truthy_mock(r.get("is_mock", False)) for r in new_rows)

    if csv_path.exists():
        existing_df = pd.read_csv(csv_path)
        mask_keep = existing_df["benchmark_type"] != benchmark_type
        if writing_real and "is_mock" in existing_df.columns:
            mask_keep = mask_keep & (~existing_df["is_mock"].apply(_is_truthy_mock))
        kept_df = existing_df[mask_keep]
        combined_df = pd.concat([kept_df, new_df], ignore_index=True)
    else:
        combined_df = new_df

    ordered_cols = [c for c in BENCHMARK_COLUMNS if c in combined_df.columns]
    extra_cols = [c for c in combined_df.columns if c not in ordered_cols]
    combined_df = combined_df[ordered_cols + extra_cols]

    tmp_path = csv_path.with_suffix(".csv.tmp")
    combined_df.to_csv(tmp_path, index=False)
    tmp_path.replace(csv_path)
