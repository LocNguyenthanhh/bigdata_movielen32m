"""PySpark ETL: Đọc CSV -> Kiểm tra chất lượng & Chuẩn hóa -> Ghi Parquet nén Snappy.

Khắc phục các vấn đề kỹ thuật:
    - Tách năm phát hành ở cuối tiêu đề bằng `RELEASE_YEAR_REGEX` (tránh bắt nhầm số
      năm ở đầu/giữa tiêu đề như "2001: A Space Odyssey (1968)" hay "(500) Days of Summer (2009)").
    - Làm sạch dữ liệu ratings: loại null, lọc miền hợp lệ [0.5, 5.0] và timestamp > 0,
      khử trùng lặp theo cặp (user_id, movie_id) giữ bản ghi mới nhất.
    - Giảm thiểu Small File Problem bằng `coalesce(1)` cho movies và `repartition("year")` cho ratings.
    - Ghi thống kê ETL ra `paths.etl_stats_json`.

Phụ trách: Nguyễn Đinh Nhật Quang (Data Engineering)
"""

import json
import re
import time
from pathlib import Path
from typing import Optional

from src.common.config import PROJECT_ROOT, load_config

RELEASE_YEAR_REGEX = r"\((\d{4})\)\s*$"


def extract_release_year(title: Optional[str]) -> Optional[int]:
    """Trích xuất năm phát hành (4 chữ số cuối tiêu đề) bằng Python thuần (dùng cho test/tra cứu)."""
    if not title:
        return None
    match = re.search(RELEASE_YEAR_REGEX, title)
    return int(match.group(1)) if match else None


def _dir_size_bytes(path: Path) -> int:
    """Tính tổng dung lượng (bytes) của tệp hoặc thư mục."""
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


try:
    from pyspark.sql import functions as F
    from pyspark.sql.types import FloatType, IntegerType, LongType, StringType, StructField, StructType
    from pyspark.sql.window import Window

    RATINGS_SCHEMA = StructType([
        StructField("userId", IntegerType(), nullable=False),
        StructField("movieId", IntegerType(), nullable=False),
        StructField("rating", FloatType(), nullable=False),
        StructField("timestamp", LongType(), nullable=False),
    ])

    MOVIES_SCHEMA = StructType([
        StructField("movieId", IntegerType(), nullable=False),
        StructField("title", StringType(), nullable=True),
        StructField("genres", StringType(), nullable=True),
    ])
    _HAS_PYSPARK = True
except ImportError:  # pragma: no cover
    _HAS_PYSPARK = False


def run_etl(env: str = "dev") -> dict:
    """Chuyển đổi ratings.csv và movies.csv sang định dạng Apache Parquet và lưu thống kê."""
    if not _HAS_PYSPARK:
        raise ImportError("Cần cài đặt PySpark để chạy ETL (pip install -r requirements.txt).")

    from src.common.spark_session import get_spark_session

    cfg = load_config(env)
    spark = get_spark_session(cfg)

    raw_folder = PROJECT_ROOT / cfg["paths"]["raw_dir"] / cfg["dataset"]["extracted_folder"]
    ratings_csv = raw_folder / "ratings.csv"
    movies_csv = raw_folder / "movies.csv"
    ratings_out = Path(PROJECT_ROOT / cfg["paths"]["ratings_parquet"])
    movies_out = Path(PROJECT_ROOT / cfg["paths"]["movies_parquet"])
    compression = cfg["etl"].get("compression", "snappy")

    start_time = time.perf_counter()
    print(f"[ETL] Đọc dữ liệu từ {raw_folder} ...")

    raw_ratings = spark.read.csv(str(ratings_csv), header=True, schema=RATINGS_SCHEMA)
    raw_count = raw_ratings.count()

    # Data Quality: loại bỏ null, giá trị ngoài miền [0.5, 5.0] / timestamp <= 0, và khử trùng lặp
    cleaned_ratings = (
        raw_ratings.withColumnRenamed("userId", "user_id")
        .withColumnRenamed("movieId", "movie_id")
        .dropna(subset=["user_id", "movie_id", "rating", "timestamp"])
        .filter((F.col("rating") >= 0.5) & (F.col("rating") <= 5.0) & (F.col("timestamp") > 0))
    )

    dedup_window = Window.partitionBy("user_id", "movie_id").orderBy(F.col("timestamp").desc())
    ratings_df = (
        cleaned_ratings.withColumn("_rn", F.row_number().over(dedup_window))
        .filter(F.col("_rn") == 1)
        .drop("_rn")
        .withColumn("year", F.year(F.from_unixtime(F.col("timestamp"))))
        .cache()
    )
    valid_count = ratings_df.count()
    dropped_count = raw_count - valid_count

    year_str = F.regexp_extract(F.col("title"), RELEASE_YEAR_REGEX, 1)
    movies_df = (
        spark.read.csv(str(movies_csv), header=True, schema=MOVIES_SCHEMA)
        .withColumnRenamed("movieId", "movie_id")
        .withColumn("release_year", F.when(F.length(year_str) == 4, year_str.cast(IntegerType())))
        .withColumn("genres", F.split(F.col("genres"), r"\|"))
    )

    print(f"[ETL] Ghi bảng movies (coalesce=1) ra Parquet tại {movies_out} ...")
    movies_df.coalesce(1).write.mode("overwrite").option("compression", compression).parquet(str(movies_out))

    print(f"[ETL] Ghi bảng ratings (repartition & partitionBy year) ra Parquet tại {ratings_out} ...")
    (
        ratings_df.repartition("year")
        .write.mode("overwrite")
        .partitionBy("year")
        .option("compression", compression)
        .parquet(str(ratings_out))
    )

    num_partitions = ratings_df.select("year").distinct().count()
    ratings_df.unpersist()
    elapsed = time.perf_counter() - start_time

    raw_bytes = _dir_size_bytes(ratings_csv) + _dir_size_bytes(movies_csv)
    parquet_bytes = _dir_size_bytes(ratings_out) + _dir_size_bytes(movies_out)
    compression_ratio = round(raw_bytes / parquet_bytes, 3) if parquet_bytes > 0 else 0.0

    stats = {
        "environment": env,
        "raw_ratings_rows": int(raw_count),
        "valid_ratings_rows": int(valid_count),
        "dropped_or_duplicate_rows": int(dropped_count),
        "year_partitions": int(num_partitions),
        "raw_csv_mb": round(raw_bytes / (1024 * 1024), 2),
        "parquet_mb": round(parquet_bytes / (1024 * 1024), 2),
        "compression_ratio": compression_ratio,
        "etl_elapsed_sec": round(elapsed, 2),
    }

    stats_path = PROJECT_ROOT / cfg["paths"].get("etl_stats_json", "data/output/etl_stats.json")
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(
        f"[ETL] Hoàn tất trong {elapsed:.2f}s | Hợp lệ: {valid_count:,}/{raw_count:,} "
        f"(loại/trùng: {dropped_count:,}) | Nén: {stats['raw_csv_mb']}MB -> {stats['parquet_mb']}MB "
        f"({compression_ratio}x)"
    )
    return stats


if __name__ == "__main__":
    run_etl()
