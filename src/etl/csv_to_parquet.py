"""PySpark ETL: CSV -> quality checks/standardization -> Snappy Parquet.

- Extract release year from the end of movie title.
- Clean ratings and keep the latest record per (user_id, movie_id).
- Partition ratings output by event_year.
- Convert genres to array<string>.
- Write ETL statistics to paths.etl_stats_json.

Designed for local Windows execution with constrained RAM. The Spark settings
are local to this ETL job; shared team Spark configuration is not modified.
"""

import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Optional

from src.common.config import PROJECT_ROOT, load_config

RELEASE_YEAR_REGEX = r"\((\d{4})\)\s*$"


def extract_release_year(title: Optional[str]) -> Optional[int]:
    """Extract the release year at the end of a movie title."""
    if not title:
        return None
    match = re.search(RELEASE_YEAR_REGEX, title)
    return int(match.group(1)) if match else None


def _dir_size_bytes(path: Path) -> int:
    """Return total size in bytes for a file or directory."""
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _remove_path(path: Path) -> None:
    """Remove a file or directory if it exists."""
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


try:
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F
    from pyspark.sql.types import (
        FloatType,
        IntegerType,
        LongType,
        StringType,
        StructField,
        StructType,
    )
    from pyspark.sql.window import Window
    from pyspark import StorageLevel

    RATINGS_SCHEMA = StructType([
        StructField("userId", IntegerType(), nullable=True),
        StructField("movieId", IntegerType(), nullable=True),
        StructField("rating", FloatType(), nullable=True),
        StructField("timestamp", LongType(), nullable=True),
    ])

    MOVIES_SCHEMA = StructType([
        StructField("movieId", IntegerType(), nullable=True),
        StructField("title", StringType(), nullable=True),
        StructField("genres", StringType(), nullable=True),
    ])

    _HAS_PYSPARK = True
except ImportError:  # pragma: no cover
    _HAS_PYSPARK = False


def run_etl(env: str = "dev") -> dict:
    """Convert MovieLens ratings.csv and movies.csv to Snappy Parquet."""
    if not _HAS_PYSPARK:
        raise ImportError(
            "Cần cài đặt PySpark để chạy ETL (pip install -r requirements.txt)."
        )

    cfg = load_config(env)

    # Set Windows networking/Hadoop environment BEFORE starting the JVM.
    if os.name == "nt":
        os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
        os.environ.setdefault("SPARK_LOCAL_HOSTNAME", "localhost")
        if not os.environ.get("HADOOP_HOME") and Path(r"C:\hadoop\bin\winutils.exe").exists():
            os.environ["HADOOP_HOME"] = r"C:\hadoop"
            os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + r"C:\hadoop\bin"

    # Conservative starting point for a 16-GB Windows machine.
    # driver.memory must be set before the Spark JVM is created.
    builder = (
        SparkSession.builder
        .appName("MovieLens-ETL")
        .master("local[4]")
        .config("spark.driver.memory", "5g")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.default.parallelism", "8")
        .config("spark.sql.shuffle.partitions", "64")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.sql.session.timeZone", "UTC")
    )

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    ratings_df = None
    ratings_staging = None
    ratings_backup = None

    try:
        raw_folder = (
            PROJECT_ROOT
            / cfg["paths"]["raw_dir"]
            / cfg["dataset"]["extracted_folder"]
        )
        ratings_csv = raw_folder / "ratings.csv"
        movies_csv = raw_folder / "movies.csv"
        ratings_out = Path(PROJECT_ROOT / cfg["paths"]["ratings_parquet"])
        movies_out = Path(PROJECT_ROOT / cfg["paths"]["movies_parquet"])
        compression = cfg.get("etl", {}).get("compression", "snappy")

        if not ratings_csv.exists():
            raise FileNotFoundError(f"Không tìm thấy file: {ratings_csv}")
        if not movies_csv.exists():
            raise FileNotFoundError(f"Không tìm thấy file: {movies_csv}")

        start_time = time.perf_counter()
        print(f"[ETL] Đọc dữ liệu từ {raw_folder} ...")
        print(
            "[ETL] Spark config: master=local[4], driver.memory=5g, "
            "shuffle.partitions=64, default.parallelism=8"
        )

        # 1. Read and clean ratings.
        raw_ratings = spark.read.csv(
            str(ratings_csv), header=True, schema=RATINGS_SCHEMA
        )
        raw_count = raw_ratings.count()

        cleaned_ratings = (
            raw_ratings
            .withColumnRenamed("userId", "user_id")
            .withColumnRenamed("movieId", "movie_id")
            .withColumnRenamed("timestamp", "event_ts")
            .dropna(subset=["user_id", "movie_id", "rating", "event_ts"])
            .filter(
                (F.col("rating") >= 0.5)
                & (F.col("rating") <= 5.0)
                & (F.col("event_ts") > 0)
            )
        )

        # Keep the latest timestamp for each user/movie pair.
        dedup_window = (
            Window
            .partitionBy("user_id", "movie_id")
            .orderBy(F.col("event_ts").desc())
        )

        ratings_df = (
            cleaned_ratings
            .withColumn("_rn", F.row_number().over(dedup_window))
            .filter(F.col("_rn") == 1)
            .drop("_rn")
            .withColumn(
                "event_year",
                F.year(F.from_unixtime(F.col("event_ts"))).cast(IntegerType()),
            )
            .select("user_id", "movie_id", "rating", "event_ts", "event_year")
            # Persist to local disk rather than JVM memory. This avoids caching
            # tens of millions of rows in the 5-GB driver heap and avoids
            # recomputing the expensive deduplication for count + write.
            .persist(StorageLevel.DISK_ONLY)
        )

        valid_count = ratings_df.count()  # Materialize disk persistence once.
        dropped_count = raw_count - valid_count
        print(f"[ETL] Ratings hợp lệ: {valid_count:,}/{raw_count:,}")
        print(f"[ETL] Ratings bị loại (invalid + duplicate): {dropped_count:,}")

        # 2. Read and transform movies.
        raw_movies = spark.read.csv(
            str(movies_csv), header=True, schema=MOVIES_SCHEMA
        )
        year_str = F.regexp_extract(F.col("title"), RELEASE_YEAR_REGEX, 1)
        movies_df = (
            raw_movies
            .withColumnRenamed("movieId", "movie_id")
            .withColumn(
                "year",
                F.when(F.length(year_str) == 4, year_str.cast(IntegerType())),
            )
            .withColumn(
                "genres",
                F.when(
                    F.col("genres").isNull()
                    | (F.col("genres") == "(no genres listed)"),
                    F.array().cast("array<string>"),
                ).otherwise(F.split(F.col("genres"), r"\|")),
            )
            .select("movie_id", "title", "genres", "year")
        )
        movies_count = movies_df.count()
        print(f"[ETL] Movies: {movies_count:,}")

        # 3. Write movies Parquet. This dataset is small enough for one file.
        movies_out.parent.mkdir(parents=True, exist_ok=True)
        print(f"[ETL] Ghi Movies (coalesce=1) ra {movies_out} ...")
        (
            movies_df.coalesce(1)
            .write.mode("overwrite")
            .option("compression", compression)
            .parquet(str(movies_out))
        )

        # 4. Write ratings partitioned by event_year.
        # Do NOT repartition by event_year: that groups every row of a year
        # into the same shuffle partition and can create oversized tasks.
        # Repartition evenly first; partitionBy still creates year=YYYY folders.
        ratings_out.parent.mkdir(parents=True, exist_ok=True)
        ratings_staging = ratings_out.with_name(ratings_out.name + "__staging")
        ratings_backup = ratings_out.with_name(ratings_out.name + "__backup")
        _remove_path(ratings_staging)
        _remove_path(ratings_backup)

        print(
            f"[ETL] Ghi Ratings Parquet theo event_year ra {ratings_out} "
            "(balanced repartition=32) ..."
        )
        (
            ratings_df.repartition(32)
            .write.mode("overwrite")
            .partitionBy("event_year")
            .option("compression", compression)
            .parquet(str(ratings_staging))
        )

        # Replace the previous output only after the staging write succeeds.
        if ratings_out.exists():
            ratings_out.rename(ratings_backup)
        try:
            ratings_staging.rename(ratings_out)
        except Exception:
            if ratings_backup.exists() and not ratings_out.exists():
                ratings_backup.rename(ratings_out)
            raise
        if ratings_backup.exists():
            _remove_path(ratings_backup)

        # Count distinct years (not physical Spark partitions or Parquet files).
        num_year_partitions = ratings_df.select("event_year").distinct().count()
        ratings_df.unpersist()
        ratings_df = None

        # 5. ETL statistics.
        elapsed = time.perf_counter() - start_time
        raw_bytes = _dir_size_bytes(ratings_csv) + _dir_size_bytes(movies_csv)
        parquet_bytes = _dir_size_bytes(ratings_out) + _dir_size_bytes(movies_out)
        compression_ratio = (
            round(raw_bytes / parquet_bytes, 3) if parquet_bytes > 0 else 0.0
        )

        stats = {
            "environment": env,
            "raw_ratings_rows": int(raw_count),
            "valid_ratings_rows": int(valid_count),
            "movies_rows": int(movies_count),
            "dropped_or_duplicate_rows": int(dropped_count),
            "event_year_partitions": int(num_year_partitions),
            "raw_csv_mb": round(raw_bytes / (1024 * 1024), 2),
            "parquet_mb": round(parquet_bytes / (1024 * 1024), 2),
            "compression_ratio": compression_ratio,
            "etl_elapsed_sec": round(elapsed, 2),
        }

        stats_path = (
            PROJECT_ROOT
            / cfg["paths"].get("etl_stats_json", "data/output/etl_stats.json")
        )
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)

        print("\n========== ETL COMPLETED ==========")
        print(f"Ratings: {valid_count:,}/{raw_count:,}")
        print(f"Movies: {movies_count:,}")
        print(f"Event-year folders: {num_year_partitions}")
        print(
            f"Storage: {stats['raw_csv_mb']}MB -> {stats['parquet_mb']}MB"
        )
        print(f"Compression ratio: {compression_ratio}x")
        print(f"Execution time: {elapsed:.2f}s")
        print(f"Statistics saved to: {stats_path}")
        print("===================================\n")
        return stats

    except Exception:
        # Keep the previous completed ratings output intact. Remove only the
        # incomplete staging directory produced by this failed attempt.
        if ratings_staging is not None and ratings_staging.exists():
            _remove_path(ratings_staging)
        raise
    finally:
        if ratings_df is not None:
            ratings_df.unpersist()
        spark.stop()


if __name__ == "__main__":
    run_etl()
