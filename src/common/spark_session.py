"""Khởi tạo SparkSession tối ưu cho xử lý dữ liệu lớn MovieLens 32M."""

import re
import subprocess
from typing import Any, Dict, Optional
from pyspark.sql import SparkSession

from src.common.config import PROJECT_ROOT, load_config

_JAVA_CHECKED = False


def warn_incompatible_java() -> Optional[int]:
    """Kiểm tra phiên bản Java hệ thống và cảnh báo nếu >= 22 (không tương thích PySpark 3.5)."""
    global _JAVA_CHECKED
    if _JAVA_CHECKED:
        return None
    _JAVA_CHECKED = True

    try:
        proc = subprocess.run(
            ["java", "-version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        output = (proc.stderr or "") + "\n" + (proc.stdout or "")
        match = re.search(r'version\s+"(\d+)(?:\.(\d+))?', output)
        if not match:
            return None
        major = int(match.group(1))
        if major == 1 and match.group(2):
            major = int(match.group(2))
        if major >= 22:
            print(
                f"[WARN] Phát hiện Java {major}. PySpark 3.5.x khuyến nghị Java 8/11/17 "
                "(Java >= 22 loại bỏ SecurityManager có thể gây lỗi khi khởi chạy Spark)."
            )
        return major
    except Exception:
        return None


def get_spark_session(
    config: Optional[Dict[str, Any]] = None,
    master_override: Optional[str] = None,
    app_name_override: Optional[str] = None,
    force_new: bool = False,
) -> SparkSession:
    """Tạo và cấu hình SparkSession với KryoSerializer, AQE, UTC Timezone và Checkpoint.

    Args:
        config: Dictionary cấu hình (nếu None sẽ tự gọi load_config()).
        master_override: Ghi đè cấu hình master (ví dụ: 'local[1]', 'local[4]' khi chạy benchmark).
        app_name_override: Ghi đè tên ứng dụng Spark.
        force_new: Dừng phiên Spark đang chạy (nếu có) để khởi tạo phiên mới cô lập hoàn toàn.

    Returns:
        Đối tượng SparkSession đã cấu hình.
    """
    warn_incompatible_java()

    cfg = config or load_config()
    spark_cfg = cfg.get("spark", {})

    app_name = app_name_override or spark_cfg.get("app_name", "MovieLens32M-RecSys")
    master = master_override or spark_cfg.get("master", "local[*]")
    driver_memory = spark_cfg.get("driver_memory", "4g")
    executor_memory = spark_cfg.get("executor_memory", "4g")
    shuffle_partitions = spark_cfg.get("shuffle_partitions", 16)
    serializer = spark_cfg.get("serializer", "org.apache.spark.serializer.KryoSerializer")
    adaptive_enabled = str(spark_cfg.get("adaptive_enabled", True)).lower()

    active = SparkSession.getActiveSession()
    if active is not None and (
        force_new or (master_override is not None and active.sparkContext.master != master_override)
    ):
        active.stop()

    builder = (
        SparkSession.builder.appName(app_name)
        .master(master)
        .config("spark.driver.memory", driver_memory)
        .config("spark.executor.memory", executor_memory)
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.serializer", serializer)
        .config("spark.sql.adaptive.enabled", adaptive_enabled)
        .config("spark.sql.session.timeZone", "UTC")
    )

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    # Thiết lập thư mục checkpoint để cắt đồ thị RDD (DAG Lineage) cho thuật toán ALS
    checkpoint_rel = cfg.get("paths", {}).get("checkpoint_dir", "data/checkpoints")
    checkpoint_dir = PROJECT_ROOT / checkpoint_rel
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    spark.sparkContext.setCheckpointDir(str(checkpoint_dir))

    return spark
