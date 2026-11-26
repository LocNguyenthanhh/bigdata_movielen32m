"""Tiện ích sinh dữ liệu giả lập (Mock Data) chuẩn Data Contract cho Tuần 2.

Giúp Lộc kiểm thử độc lập các script Benchmark, Plot và Streamlit Demo
ngay cả khi chưa chạy ETL trên toàn bộ 32M dòng dữ liệu thật.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.common.config import PROJECT_ROOT, load_config


SAMPLE_MOVIES = [
    (1, "Toy Story (1995)", 1995, ["Adventure", "Animation", "Children", "Comedy", "Fantasy"]),
    (2, "Jumanji (1995)", 1995, ["Adventure", "Children", "Fantasy"]),
    (260, "Star Wars: Episode IV - A New Hope (1977)", 1977, ["Action", "Adventure", "Sci-Fi"]),
    (296, "Pulp Fiction (1994)", 1994, ["Comedy", "Crime", "Drama", "Thriller"]),
    (318, "Shawshank Redemption, The (1994)", 1994, ["Crime", "Drama"]),
    (356, "Forrest Gump (1994)", 1994, ["Comedy", "Drama", "Romance", "War"]),
    (480, "Jurassic Park (1993)", 1993, ["Action", "Adventure", "Sci-Fi", "Thriller"]),
    (527, "Schindler's List (1993)", 1993, ["Drama", "War"]),
    (589, "Terminator 2: Judgment Day (1991)", 1991, ["Action", "Sci-Fi"]),
    (593, "Silence of the Lambs, The (1991)", 1991, ["Crime", "Horror", "Thriller"]),
    (1196, "Star Wars: Episode V - The Empire Strikes Back (1980)", 1980, ["Action", "Adventure", "Sci-Fi"]),
    (1198, "Raiders of the Lost Ark (1981)", 1981, ["Action", "Adventure"]),
    (1210, "Star Wars: Episode VI - Return of the Jedi (1983)", 1983, ["Action", "Adventure", "Sci-Fi"]),
    (1270, "Back to the Future (1985)", 1985, ["Adventure", "Comedy", "Sci-Fi"]),
    (2571, "Matrix, The (1999)", 1999, ["Action", "Sci-Fi", "Thriller"]),
    (2959, "Fight Club (1999)", 1999, ["Action", "Crime", "Drama", "Thriller"]),
    (4993, "Lord of the Rings: The Fellowship of the Ring, The (2001)", 2001, ["Adventure", "Fantasy"]),
    (5952, "Lord of the Rings: The Two Towers, The (2002)", 2002, ["Adventure", "Fantasy"]),
    (7153, "Lord of the Rings: The Return of the King, The (2003)", 2003, ["Action", "Adventure", "Drama", "Fantasy"]),
    (58559, "Dark Knight, The (2008)", 2008, ["Action", "Crime", "Drama", "IMAX"]),
    (79132, "Inception (2010)", 2010, ["Action", "Crime", "Drama", "Mystery", "Sci-Fi", "Thriller"]),
    (109487, "Interstellar (2014)", 2014, ["Sci-Fi", "IMAX"]),
]


def ensure_mock_outputs(env: str = "dev") -> None:
    """Sinh dữ liệu mẫu cho benchmark_results.csv, metrics.json và Parquet nếu chưa tồn tại."""
    cfg = load_config(env)
    rng = np.random.default_rng(int(cfg["project"]["seed"]))

    # 1. Sinh benchmark_results.csv mẫu (Speedup + Scaling trên mẫu 5% và 100%)
    csv_path = PROJECT_ROOT / cfg["paths"]["benchmark_csv"]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists():
        benchmark_rows = [
            # Bài đo 1: Speedup theo số Cores (trên tập Dev 5% ~ 1.6M ratings)
            {
                "benchmark_type": "speedup",
                "cores": 1,
                "sample_fraction": 0.05,
                "num_records": 1600010,
                "io_time_sec": 3.80,
                "als_train_sec": 38.40,
                "total_sec": 42.20,
                "speedup": 1.000,
                "efficiency": 1.000,
                "seq_fraction_est": 0.115,
                "amdahl_theoretical": 1.000,
                "throughput_rec_per_sec": 37915,
            },
            {
                "benchmark_type": "speedup",
                "cores": 2,
                "sample_fraction": 0.05,
                "num_records": 1600010,
                "io_time_sec": 3.45,
                "als_train_sec": 20.65,
                "total_sec": 24.10,
                "speedup": 1.751,
                "efficiency": 0.876,
                "seq_fraction_est": 0.142,
                "amdahl_theoretical": 1.794,
                "throughput_rec_per_sec": 66390,
            },
            {
                "benchmark_type": "speedup",
                "cores": 4,
                "sample_fraction": 0.05,
                "num_records": 1600010,
                "io_time_sec": 3.20,
                "als_train_sec": 11.95,
                "total_sec": 15.15,
                "speedup": 2.785,
                "efficiency": 0.696,
                "seq_fraction_est": 0.145,
                "amdahl_theoretical": 2.952,
                "throughput_rec_per_sec": 105611,
            },
            {
                "benchmark_type": "speedup",
                "cores": 8,
                "sample_fraction": 0.05,
                "num_records": 1600010,
                "io_time_sec": 3.10,
                "als_train_sec": 7.85,
                "total_sec": 10.95,
                "speedup": 3.854,
                "efficiency": 0.482,
                "seq_fraction_est": 0.148,
                "amdahl_theoretical": 4.260,
                "throughput_rec_per_sec": 146120,
            },
            # Bài đo 2: Data Scalability (5%, 20%, 50%, 100% trên 4 cores)
            {
                "benchmark_type": "scaling",
                "cores": 4,
                "sample_fraction": 0.05,
                "num_records": 1600010,
                "io_time_sec": 3.20,
                "als_train_sec": 11.95,
                "total_sec": 15.15,
                "speedup": 1.000,
                "efficiency": 1.000,
                "seq_fraction_est": 0.145,
                "amdahl_theoretical": 1.000,
                "throughput_rec_per_sec": 105611,
            },
            {
                "benchmark_type": "scaling",
                "cores": 4,
                "sample_fraction": 0.20,
                "num_records": 6400040,
                "io_time_sec": 8.40,
                "als_train_sec": 34.20,
                "total_sec": 42.60,
                "speedup": 1.000,
                "efficiency": 1.000,
                "seq_fraction_est": 0.145,
                "amdahl_theoretical": 1.000,
                "throughput_rec_per_sec": 150236,
            },
            {
                "benchmark_type": "scaling",
                "cores": 4,
                "sample_fraction": 0.50,
                "num_records": 16000102,
                "io_time_sec": 18.10,
                "als_train_sec": 76.50,
                "total_sec": 94.60,
                "speedup": 1.000,
                "efficiency": 1.000,
                "seq_fraction_est": 0.145,
                "amdahl_theoretical": 1.000,
                "throughput_rec_per_sec": 169134,
            },
            {
                "benchmark_type": "scaling",
                "cores": 4,
                "sample_fraction": 1.00,
                "num_records": 32000204,
                "io_time_sec": 34.80,
                "als_train_sec": 148.60,
                "total_sec": 183.40,
                "speedup": 1.000,
                "efficiency": 1.000,
                "seq_fraction_est": 0.145,
                "amdahl_theoretical": 1.000,
                "throughput_rec_per_sec": 174483,
            },
        ]
        pd.DataFrame(benchmark_rows).to_csv(csv_path, index=False)
        print(f"[MOCK] Đã tạo dữ liệu mẫu Benchmark tại: {csv_path}")

    # 2. Sinh metrics.json mẫu
    metrics_path = PROJECT_ROOT / cfg["paths"]["metrics_json"]
    if not metrics_path.exists():
        metrics = {
            "environment": env,
            "sample_fraction": cfg.get("data", {}).get("sample_fraction", 0.05),
            "rank": cfg["als"]["rank"],
            "max_iter": cfg["als"]["max_iter"],
            "reg_param": cfg["als"]["reg_param"],
            "rmse": 0.8142,
            "precision_at_10": 0.7420,
            "ndcg_at_10": 0.7865,
            "train_time_sec": 11.95,
        }
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"[MOCK] Đã tạo metrics mẫu tại: {metrics_path}")

    # 3. Sinh movies, ratings và topn_recommendations Parquet mẫu phục vụ Demo
    movies_path = Path(PROJECT_ROOT / cfg["paths"]["movies_parquet"])
    topn_path = Path(PROJECT_ROOT / cfg["paths"]["topn_parquet"])
    ratings_path = Path(PROJECT_ROOT / cfg["paths"]["ratings_parquet"])

    if not movies_path.exists():
        movies_path.mkdir(parents=True, exist_ok=True)
        movies_df = pd.DataFrame(
            SAMPLE_MOVIES,
            columns=["movie_id", "title", "release_year", "genres"],
        )
        movies_df.to_parquet(movies_path / "part-00000.parquet", index=False)

    if not ratings_path.exists() or not topn_path.exists():
        ratings_path.mkdir(parents=True, exist_ok=True)
        topn_path.mkdir(parents=True, exist_ok=True)
        movie_ids = [m[0] for m in SAMPLE_MOVIES]
        ratings_rows = []
        topn_rows = []

        for user_id in range(1, 21):
            watched = rng.choice(movie_ids, size=6, replace=False)
            unwatched = [m for m in movie_ids if m not in watched]
            for mid in watched:
                ratings_rows.append({
                    "user_id": int(user_id),
                    "movie_id": int(mid),
                    "rating": float(rng.choice([3.5, 4.0, 4.5, 5.0])),
                    "timestamp": 1700000000,
                    "year": 2023,
                })
            scores = sorted(rng.uniform(3.8, 4.95, size=len(unwatched)), reverse=True)
            for rank_idx, (mid, sc) in enumerate(zip(unwatched[:10], scores[:10]), start=1):
                topn_rows.append({
                    "user_id": int(user_id),
                    "movie_id": int(mid),
                    "score": round(float(sc), 3),
                    "rank": rank_idx,
                })

        pd.DataFrame(ratings_rows).to_parquet(ratings_path / "part-00000.parquet", index=False)
        pd.DataFrame(topn_rows).to_parquet(topn_path / "part-00000.parquet", index=False)
        print("[MOCK] Đã tạo dữ liệu Parquet mẫu cho Demo tại data/lake/ và data/output/.")


if __name__ == "__main__":
    ensure_mock_outputs("dev")
