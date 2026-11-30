"""Giao diện Streamlit 2 Tab phục vụ Demo & Báo cáo:
    - Tab 1: Tra cứu Gợi ý Cá nhân hóa (Lịch sử đã xem vs. Top-N Gợi ý mới + Cold-start Bayesian Popularity)
    - Tab 2: Dashboard Đánh giá Hiệu năng Phân tán (Chất lượng Ranking + HPC Benchmark & Định luật Amdahl)

Phụ trách: Nguyễn Thanh Lộc (2311958)
Chạy lệnh: streamlit run src/demo/app_demo.py
"""

import json
import math
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

try:
    import streamlit as st
except ImportError:  # pragma: no cover
    st = None  # type: ignore[assignment]

from src.benchmarks.metrics_math import _is_truthy_mock
from src.benchmarks.mock_data import ensure_mock_outputs
from src.common.config import PROJECT_ROOT, load_config


def extract_ranking_metric(metrics: Dict[str, Any], metric_key: str = "ndcg@10") -> Optional[float]:
    """Đọc chỉ số ranking từ `metrics.json` (ưu tiên `als_filtered_ranking` -> `als_ranking` -> khóa cũ)."""
    if not metrics:
        return None
    for section in ("als_filtered_ranking", "als_ranking"):
        block = metrics.get(section)
        if isinstance(block, dict) and metric_key in block and block[metric_key] is not None:
            return float(block[metric_key])

    legacy_key = metric_key.replace("@", "_at_")
    if legacy_key in metrics and metrics[legacy_key] is not None:
        return float(metrics[legacy_key])
    return None


def has_matching_genre(genres: Any, selected_genres: List[str]) -> bool:
    """Kiểm tra an toàn một mảng thể loại (`list`, `tuple`, `np.ndarray`, `None`, `NaN`) có khớp bộ lọc."""
    if not selected_genres:
        return True
    if genres is None:
        return False
    if isinstance(genres, float) and math.isnan(genres):
        return False
    if isinstance(genres, (list, tuple, set, np.ndarray)):
        genre_set = {str(g) for g in genres}
        return any(sel in genre_set for sel in selected_genres)
    if isinstance(genres, str):
        return any(sel in genres for sel in selected_genres)
    return False


def main() -> None:
    if st is None:
        raise ImportError("Cần cài đặt `streamlit` để chạy giao diện Demo (pip install -r requirements.txt).")
    st.set_page_config(page_title="MovieLens 32M - Spark ALS & HPC Benchmark", layout="wide")
    st.title("🎬 Hệ thống Gợi ý Phim Quy mô lớn (MovieLens 32M – Spark MLlib ALS)")
    st.caption(
        "**Nhóm 261_01**: Nguyễn Thanh Lộc (2311958) • Nguyễn Đinh Nhật Quang (2470068) • Nguyễn Văn Tâm (2570358) "
        "| **GVHD**: GS. TS. Thoại Nam – TS. Lê Thanh Vân"
    )

    with st.sidebar:
        st.header("⚙️ Cấu hình hiển thị")
        env = st.selectbox("Môi trường cấu hình:", ["dev", "prod"], index=0)
        preview_mock = st.checkbox("Chế độ xem thử dữ liệu mẫu (Mock)", value=False)

    cfg = load_config(env)
    if preview_mock:
        mock_root = Path(st.session_state.setdefault("_mock_dir", tempfile.mkdtemp(prefix="ml32m_demo_")))
        ensure_mock_outputs(env=env, base_dir=mock_root)
        active_root = mock_root
        st.warning("⚠️ Đang hiển thị DỮ LIỆU MÔ PHỎNG (MOCK) chỉ phục vụ xem thử giao diện — không dùng cho báo cáo chính thức.")
    else:
        active_root = PROJECT_ROOT

    topn_path = active_root / cfg["paths"]["topn_parquet"]
    movies_path = active_root / cfg["paths"]["movies_parquet"]
    ratings_path = active_root / cfg["paths"]["ratings_parquet"]
    popular_path = active_root / cfg["paths"].get("popular_parquet", "data/output/popular_movies.parquet")
    metrics_path = active_root / cfg["paths"]["metrics_json"]
    bench_csv = active_root / cfg["paths"]["benchmark_csv"]
    figures_dir = PROJECT_ROOT / cfg["paths"]["figures_dir"]

    tab_rec, tab_hpc = st.tabs([
        "🎯 Tab 1: Tra cứu Gợi ý Cá nhân hóa (Top-N & Cold-start)",
        "⚡ Tab 2: Đánh giá Chất lượng & Hiệu năng Phân tán (HPC)",
    ])

    # -------------------------------------------------------------------------
    # TAB 1: TRA CỨU GỢI Ý CÁ NHÂN HÓA + COLD-START BAYESIAN POPULARITY
    # -------------------------------------------------------------------------
    with tab_rec:
        if not topn_path.exists() or not movies_path.exists():
            st.warning(
                "Chưa có dữ liệu thực thi thật trong `data/lake/` và `data/output/`. "
                "Vui lòng chạy `python run_pipeline.py --env dev` hoặc bật **Chế độ xem thử dữ liệu mẫu (Mock)** ở thanh bên trái."
            )
        else:
            recs_df = pd.read_parquet(topn_path)
            movies_df = pd.read_parquet(movies_path)
            ratings_df = pd.read_parquet(ratings_path) if ratings_path.exists() else pd.DataFrame()

            available_users = sorted(recs_df["user_id"].unique().tolist())
            available_users_set = set(available_users)

            col_ctrl1, col_ctrl2 = st.columns([1, 2])
            with col_ctrl1:
                user_id = int(
                    st.number_input(
                        "👤 Nhập User ID (nhập ID chưa có lịch sử → gợi ý Cold-start):",
                        min_value=0,
                        value=int(available_users[0]) if available_users else 1,
                        step=1,
                    )
                )
            with col_ctrl2:
                all_genres = sorted(
                    {str(g) for glist in movies_df["genres"].dropna() if isinstance(glist, (list, tuple, np.ndarray)) for g in glist}
                )
                selected_genres = st.multiselect("🎭 Lọc theo thể loại phim (tuỳ chọn):", all_genres)

            if user_id not in available_users_set:
                st.info(
                    f"User #{user_id} chưa có lịch sử đánh giá → sử dụng gợi ý dự phòng theo "
                    "**Bayesian Popularity (Cold-start)**."
                )
                if not popular_path.exists():
                    st.warning("Chưa có bảng Bayesian Popularity (`popular_movies.parquet`).")
                else:
                    top_n = int(cfg["als"].get("top_n", 20))
                    popular_df = (
                        pd.read_parquet(popular_path)
                        .sort_values("rank")
                        .merge(movies_df, on="movie_id", how="left")
                    )
                    if selected_genres:
                        popular_df = popular_df[
                            popular_df["genres"].apply(lambda gs: has_matching_genre(gs, selected_genres))
                        ]
                    popular_df = popular_df.head(top_n)
                    st.dataframe(
                        popular_df[
                            ["rank", "movie_id", "title", "release_year", "genres", "num_ratings", "avg_rating", "bayes_score"]
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )
            else:
                col_hist, col_topn = st.columns(2)
                with col_hist:
                    st.subheader(f"📼 Phim User #{user_id} đã đánh giá cao")
                    if not ratings_df.empty:
                        user_hist = (
                            ratings_df[ratings_df["user_id"] == user_id]
                            .merge(movies_df, on="movie_id", how="left")
                            .sort_values("rating", ascending=False)
                            .head(20)
                        )
                        st.dataframe(
                            user_hist[["movie_id", "title", "release_year", "genres", "rating"]],
                            use_container_width=True,
                            hide_index=True,
                        )
                    else:
                        st.info("Chưa có dữ liệu lịch sử ratings.")

                with col_topn:
                    st.subheader(f"✨ Top Phim Gợi ý Mới cho User #{user_id} (Chưa xem)")
                    user_recs = (
                        recs_df[recs_df["user_id"] == user_id]
                        .merge(movies_df, on="movie_id", how="left")
                        .sort_values("rank")
                    )
                    if selected_genres:
                        user_recs = user_recs[
                            user_recs["genres"].apply(lambda gs: has_matching_genre(gs, selected_genres))
                        ]
                    st.dataframe(
                        user_recs[["rank", "movie_id", "title", "release_year", "genres", "score"]],
                        use_container_width=True,
                        hide_index=True,
                    )

    # -------------------------------------------------------------------------
    # TAB 2: DASHBOARD CHẤT LƯỢNG MÔ HÌNH & HIỆU NĂNG HPC
    # -------------------------------------------------------------------------
    with tab_hpc:
        if metrics_path.exists():
            with open(metrics_path, "r", encoding="utf-8") as f:
                metrics = json.load(f)
            if metrics.get("is_mock"):
                st.warning("⚠️ `metrics.json` đang chứa số liệu mô phỏng (Mock).")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("RMSE (Tập Test)", f"{metrics.get('rmse', 0):.4f}")
            ndcg10 = extract_ranking_metric(metrics, "ndcg@10")
            m2.metric("NDCG@10 (ALS có lọc)", f"{ndcg10:.4f}" if ndcg10 is not None else "N/A")
            m3.metric("ALS Rank / MaxIter", f"{metrics.get('rank')} / {metrics.get('max_iter')}")
            m4.metric("Thời gian Train", f"{metrics.get('train_time_sec', 0):.2f} s")

            ranking_rows = []
            for label, key in [
                ("ALS có lọc (Filtered)", "als_filtered_ranking"),
                ("ALS thô (Raw)", "als_ranking"),
                ("Bayesian Popularity (Baseline)", "popularity_baseline_ranking"),
            ]:
                blk = metrics.get(key)
                if isinstance(blk, dict):
                    ranking_rows.append({
                        "Phương pháp": label,
                        "P@10": blk.get("precision@10"),
                        "NDCG@10": blk.get("ndcg@10"),
                        "P@20": blk.get("precision@20"),
                        "NDCG@20": blk.get("ndcg@20"),
                        "Coverage": blk.get("catalog_coverage"),
                    })
            if ranking_rows:
                st.subheader("📊 Đối chiếu Chất lượng Xếp hạng (Ranking Benchmark)")
                st.dataframe(pd.DataFrame(ranking_rows), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("📈 Biểu đồ Thực nghiệm HPC (Speedup, Efficiency & Data Scalability)")
        fig_cols = st.columns(3)
        has_any_fig = False
        for idx, (fname, caption) in enumerate([
            ("amdahl_speedup.png", "1. Kiểm chứng Định luật Amdahl (Speedup)"),
            ("parallel_efficiency.png", "2. Hiệu suất Song song & Phân rã I/O vs ALS"),
            ("data_scalability.png", "3. Khả năng Mở rộng theo Dữ liệu (5% -> 100%)"),
        ]):
            fpath = figures_dir / fname
            if fpath.exists():
                has_any_fig = True
                fig_cols[idx].image(str(fpath), caption=caption, use_container_width=True)
        if not has_any_fig:
            st.info("Chưa có biểu đồ HPC thật trong `reports/figures/`. Chạy `python -m src.benchmarks.plot_benchmarks` sau khi có dữ liệu đo.")

        if bench_csv.exists():
            bench_df = pd.read_csv(bench_csv)
            if "is_mock" in bench_df.columns and bench_df["is_mock"].apply(_is_truthy_mock).any():
                st.warning("⚠️ Bảng `benchmark_results.csv` có chứa dòng mô phỏng (is_mock=True).")
            st.subheader("📋 Bảng Số liệu Thực nghiệm Chi tiết (`benchmark_results.csv`)")
            st.dataframe(bench_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
