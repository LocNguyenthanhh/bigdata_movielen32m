"""Script tự động tải và giải nén bộ dữ liệu MovieLens 32M (an toàn với tệp tải dở/lỗi).

Phụ trách: Nguyễn Đinh Nhật Quang (Data Engineering)
"""

import zipfile
from pathlib import Path
import requests
from tqdm import tqdm

from src.common.config import PROJECT_ROOT, load_config


def _download_zip_atomic(url: str, zip_path: Path) -> None:
    """Tải tệp ZIP vào tệp tạm `.part`, kiểm tra tính toàn vẹn trước khi đổi tên."""
    part_path = zip_path.with_suffix(".zip.part")
    if part_path.exists():
        part_path.unlink()

    print(f"[INFO] Đang tải MovieLens 32M từ {url} ...")
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    total_size = int(response.headers.get("content-length", 0))

    with open(part_path, "wb") as file, tqdm(
        desc=zip_path.name,
        total=total_size,
        unit="iB",
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for data in response.iter_content(chunk_size=1024 * 1024):
            size = file.write(data)
            bar.update(size)

    if not zipfile.is_zipfile(part_path):
        part_path.unlink(missing_ok=True)
        raise zipfile.BadZipFile(f"Tệp tải về không phải định dạng ZIP hợp lệ: {url}")

    part_path.replace(zip_path)


def download_and_extract(env: str = "dev") -> Path:
    """Tải file ml-32m.zip từ GroupLens và giải nén vào thư mục data/raw/."""
    cfg = load_config(env)
    url = cfg["dataset"]["url"]
    zip_name = cfg["dataset"]["zip_name"]
    raw_dir = PROJECT_ROOT / cfg["paths"]["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)

    zip_path = raw_dir / zip_name
    extracted_dir = raw_dir / cfg["dataset"]["extracted_folder"]

    if extracted_dir.exists() and (extracted_dir / "ratings.csv").exists() and (extracted_dir / "movies.csv").exists():
        print(f"[INFO] Dữ liệu đã tồn tại tại: {extracted_dir}")
        return extracted_dir

    if zip_path.exists() and not zipfile.is_zipfile(zip_path):
        print(f"[WARN] Phát hiện tệp nén lỗi/tải dở {zip_path}, xóa và tải lại...")
        zip_path.unlink()

    if not zip_path.exists():
        _download_zip_atomic(url, zip_path)

    print(f"[INFO] Đang giải nén {zip_path} vào {raw_dir} ...")
    try:
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(raw_dir)
    except zipfile.BadZipFile:
        print(f"[WARN] Giải nén thất bại do tệp lỗi {zip_path}, đang tải lại...")
        zip_path.unlink(missing_ok=True)
        _download_zip_atomic(url, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(raw_dir)

    print(f"[INFO] Hoàn tất chuẩn bị dữ liệu thô tại: {extracted_dir}")
    return extracted_dir


if __name__ == "__main__":
    download_and_extract()
