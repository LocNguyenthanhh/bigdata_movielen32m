"""Tiện ích sinh dữ liệu giả lập (Mock Data) chuẩn Data Contract phục vụ xem thử (preview) và kiểm thử.

LƯU Ý: Mọi dữ liệu do mô-đun này tạo ra đều được gắn cờ `is_mock: true` / `is_mock: True`
và KHÔNG được sử dụng làm số liệu thực nghiệm trong báo cáo chính thức.
"""

import argparse
import json
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd

from src.benchmarks.metrics_math import BENCHMARK_COLUMNS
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


def ensure_mock_outputs(env: str = "dev", base_dir: Optional[Path] = None) -> Path:
    """Sinh dữ liệu mẫu (gắn cờ `is_mock=True`) dưới `base_dir` (mặc định PROJECT_ROOT)."""
    cfg = load_config(env)
    root = Path(base_dir) if base_dir is not None else PROJECT_ROOT
    rng = np.random.default_rng(int(cfg["project"]["seed"]))

    # 1. Sinh benchmark_results.csv mẫu (đúng schema BENCHMARK_COLUMNS + is_mock=True)
    csv_path = root / cfg["paths"]["benchmark_csv"]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists():
        benchmark_rows = [
            {
                "benchmark_type": "speedup",
                "cores": 1,
                "sample_fraction": 0.05,
                "num_records": 1600010,
                "io_time_mean": 3.80,
                "io_time_std": 0.12,
                "als_train_mean": 38.40,
                "als_train_std": 0.85,
                "total_sec": 42.20,
                "total_sec_std": 0.90,
                "speedup": 1.000,
                "speedup_std": 0.000,
                "efficiency": 1.000,
                "karp_flatt_e": None,
                "amdahl_theoretical": 1.000,
                "gustafson_theoretical": 1.000,
                "throughput_rec_per_sec": 37915,
                "repeats": 3,
                "is_mock": True,
            },
            {
                "benchmark_type": "speedup",
                "cores": 2,
                "sample_fraction": 0.05,
                "num_records": 1600010,
                "io_time_mean": 3.45,
                "io_time_std": 0.10,
                "als_train_mean": 20.65,
                "als_train_std": 0.55,
                "total_sec": 24.10,
                "total_sec_std": 0.58,
                "speedup": 1.751,
                "speedup_std": 0.056,
                "efficiency": 0.876,
                "karp_flatt_e": 0.1420,
                "amdahl_theoretical": 1.794,
                "gustafson_theoretical": 1.855,
                "throughput_rec_per_sec": 66390,
                "repeats": 3,
                "is_mock": True,
            },
            {
                "benchmark_type": "speedup",
                "cores": 4,
                "sample_fraction": 0.05,
                "num_records": 1600010,
                "io_time_mean": 3.20,
                "io_time_std": 0.09,
                "als_train_mean": 11.95,
                "als_train_std": 0.35,
                "total_sec": 15.15,
                "total_sec_std": 0.38,
                "speedup": 2.785,
                "speedup_std": 0.091,
                "efficiency": 0.696,
                "karp_flatt_e": 0.1450,
                "amdahl_theoretical": 2.952,
                "gustafson_theoretical": 3.565,
                "throughput_rec_per_sec": 105611,
                "repeats": 3,
                "is_mock": True,
            },
            {
                "benchmark_type": "scaling",
                "cores": 4,
                "sample_fraction": 0.05,
                "num_records": 1600010,
                "io_time_mean": 3.20,
                "io_time_std": 0.09,
                "als_train_mean": 11.95,
                "als_train_std": 0.35,
                "total_sec": 15.15,
                "total_sec_std": 0.38,
                "speedup": None,
                "speedup_std": None,
                "efficiency": None,
                "karp_flatt_e": None,
                "amdahl_theoretical": None,
                "gustafson_theoretical": None,
                "throughput_rec_per_sec": 105611,
                "repeats": 3,
                "is_mock": True,
            },
            {
                "benchmark_type": "scaling",
                "cores": 4,
                "sample_fraction": 0.20,
                "num_records": 6400040,
                "io_time_mean": 8.40,
                "io_time_std": 0.21,
                "als_train_mean": 34.20,
                "als_train_std": 0.92,
                "total_sec": 42.60,
                "total_sec_std": 0.95,
                "speedup": None,
                "speedup_std": None,
                "efficiency": None,
                "karp_flatt_e": None,
                "amdahl_theoretical": None,
                "gustafson_theoretical": None,
                "throughput_rec_per_sec": 150236,
                "repeats": 3,
                "is_mock": True,
            },
            {
                "benchmark_type": "scaling",
                "cores": 4,
                "sample_fraction": 0.50,
                "num_records": 16000102,
                "io_time_mean": 18.10,
                "io_time_std": 0.45,
                "als_train_mean": 76.50,
                "als_train_std": 1.80,
                "total_sec": 94.60,
                "total_sec_std": 1.88,
                "speedup": None,
                "speedup_std": None,
                "efficiency": None,
                "karp_flatt_e": None,
                "amdahl_theoretical": None,
                "gustafson_theoretical": None,
                "throughput_rec_per_sec": 169134,
                "repeats": 3,
                "is_mock": True,
            },
            {
                "benchmark_type": "scaling",
                "cores": 4,
                "sample_fraction": 1.00,
                "num_records": 32000204,
                "io_time_mean": 34.80,
                "io_time_std": 0.88,
                "als_train_mean": 148.60,
                "als_train_std": 3.40,
                "total_sec": 183.40,
                "total_sec_std": 3.55,
                "speedup": None,
                "speedup_std": None,
                "efficiency": None,
                "karp_flatt_e": None,
                "amdahl_theoretical": None,
                "gustafson_theoretical": None,
                "throughput_rec_per_sec": 174483,
                "repeats": 3,
                "is_mock": True,
            },
        ]
        pd.DataFrame(benchmark_rows)[BENCHMARK_COLUMNS].to_csv(csv_path, index=False)
        print(f"[MOCK] Đã tạo benchmark mẫu tại: {csv_path}")

    # 2. Sinh metrics.json mẫu khớp đúng cấu trúc khóa của evaluate_model.py
    metrics_path = root / cfg["paths"]["metrics_json"]
    if not metrics_path.exists():
        metrics = {
            "is_mock": True,
            "environment": env,
            "sample_fraction": cfg.get("data", {}).get("sample_fraction", 0.05),
            "rank": cfg["als"]["rank"],
            "max_iter": cfg["als"]["max_iter"],
            "reg_param": cfg["als"]["reg_param"],
            "train_time_sec": 11.95,
            "rmse": 0.8142,
            "rmse_clipped": 0.8095,
            "ranking_protocol": {
                "split_strategy": "random",
                "relevance_threshold": 4.0,
                "user_sample": 20000,
                "eval_users": 20,
                "excluded_cold_users": 0,
            },
            "als_ranking": {
                "ranking_eval_users": 20,
                "users_with_empty_recs": 0,
                "precision@10": 0.0120,
                "ndcg@10": 0.0185,
                "precision@20": 0.0105,
                "ndcg@20": 0.0210,
            },
            "als_filtered_ranking": {
                "ranking_eval_users": 20,
                "users_with_empty_recs": 0,
                "precision@10": 0.0710,
                "ndcg@10": 0.0942,
                "precision@20": 0.0580,
                "ndcg@20": 0.1035,
            },
            "popularity_baseline_ranking": {
                "ranking_eval_users": 20,
                "users_with_empty_recs": 0,
                "precision@10": 0.0310,
                "ndcg@10": 0.0415,
                "precision@20": 0.0265,
                "ndcg@20": 0.0480,
            },
            "cold_start": {
                "test_rows": 40,
                "test_users": 20,
                "cold_users": 1,
                "cold_user_rows": 2,
                "cold_item_rows": 0,
                "cold_rows": 2,
                "cold_rows_ratio": 0.05,
                "global_mean_rating": 4.2,
                "rmse_cold_rows_bayesian_fallback": 0.91,
                "rmse_cold_rows_global_mean": 1.05,
            },
        }
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"[MOCK] Đã tạo metrics mẫu tại: {metrics_path}")

    # 3. Sinh movies, ratings, topn_recommendations và popular_movies Parquet mẫu phục vụ Demo
    movies_path = root / cfg["paths"]["movies_parquet"]
    topn_path = root / cfg["paths"]["topn_parquet"]
    ratings_path = root / cfg["paths"]["ratings_parquet"]
    popular_path = root / cfg["paths"].get("popular_parquet", "data/output/popular_movies.parquet")

    if not movies_path.exists():
        movies_path.mkdir(parents=True, exist_ok=True)
        movies_df = pd.DataFrame(
            SAMPLE_MOVIES,
            columns=["movie_id", "title", "release_year", "genres"],
        )
        movies_df.to_parquet(movies_path / "part-00000.parquet", index=False)

    if not ratings_path.exists() or not topn_path.exists() or not popular_path.exists():
        ratings_path.mkdir(parents=True, exist_ok=True)
        topn_path.mkdir(parents=True, exist_ok=True)
        popular_path.mkdir(parents=True, exist_ok=True)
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

        ratings_df = pd.DataFrame(ratings_rows)
        ratings_df.to_parquet(ratings_path / "part-00000.parquet", index=False)
        pd.DataFrame(topn_rows).to_parquet(topn_path / "part-00000.parquet", index=False)

        # Tạo popular_movies.parquet đúng schema cold_start.py
        pop_stats = (
            ratings_df.groupby("movie_id")["rating"]
            .agg(num_ratings="count", avg_rating="mean")
            .reset_index()
        )
        global_c = float(ratings_df["rating"].mean())
        prior_m = max(float(pop_stats["num_ratings"].quantile(0.90)), 1.0)
        pop_stats["bayes_score"] = (
            (pop_stats["num_ratings"] / (pop_stats["num_ratings"] + prior_m)) * pop_stats["avg_rating"]
            + (prior_m / (pop_stats["num_ratings"] + prior_m)) * global_c
        )
        pop_stats = pop_stats.sort_values(["bayes_score", "num_ratings"], ascending=[False, False]).reset_index(drop=True)
        pop_stats["rank"] = pop_stats.index + 1
        pop_stats.to_parquet(popular_path / "part-00000.parquet", index=False)
        print("[MOCK] Đã tạo dữ liệu Parquet mẫu (bao gồm popular_movies) cho Preview.")

    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sinh dữ liệu giả lập phục vụ xem thử (Mock Preview)")
    parser.add_argument("--env", default="dev", choices=["dev", "prod"])
    parser.add_argument("--output-dir", default=None, help="Thư mục gốc để ghi dữ liệu mẫu (khuyến nghị dùng thư mục tạm)")
    args = parser.parse_args()
    out_root = Path(args.output_dir) if args.output_dir else None
    ensure_mock_outputs(env=args.env, base_dir=out_root)
