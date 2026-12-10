"""Giao diện Streamlit phục vụ Demo Gợi ý Phim Cá nhân hóa:
    - Tra cứu gợi ý cho người dùng (Lịch sử đánh giá cao vs. Top-N Phim gợi ý mới)
    - Tự động chuyển sang Bayesian Popularity (Cold-start) với người dùng mới

Phụ trách: Nguyễn Thanh Lộc (2311958)
Chạy lệnh: streamlit run src/demo/app_demo.py
"""

import math
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

try:
    import streamlit as st
except ImportError:  # pragma: no cover
    st = None  # type: ignore[assignment]

from src.common.config import PROJECT_ROOT, load_config


def _cache_data(func: Callable[..., Any]) -> Callable[..., Any]:
    """Bọc `st.cache_data(show_spinner=False)` an toàn kể cả khi chạy kiểm thử không có Streamlit."""
    if st is None:
        return func
    return st.cache_data(show_spinner=False)(func)


@_cache_data
def _load_movies(path_str: str) -> pd.DataFrame:
    df = pd.read_parquet(path_str)
    if "release_year" not in df.columns and "year" in df.columns:
        df = df.rename(columns={"year": "release_year"})
    return df


@_cache_data
def _load_topn(path_str: str) -> pd.DataFrame:
    return pd.read_parquet(path_str)


@_cache_data
def _load_popular(path_str: str) -> pd.DataFrame:
    return pd.read_parquet(path_str)


@_cache_data
def _load_user_ratings(path_str: str, user_id: int) -> pd.DataFrame:
    """Chỉ đọc các dòng đánh giá của đúng `user_id` từ Parquet Lake nhờ predicate pushdown."""
    return pd.read_parquet(
        path_str,
        columns=["user_id", "movie_id", "rating"],
        filters=[("user_id", "==", int(user_id))],
    )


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
    st.set_page_config(page_title="MovieLens 32M - Gợi ý Phim Cá nhân hóa", layout="wide")
    st.title("🎬 Gợi ý Phim Cá nhân hóa (MovieLens 32M – Spark MLlib ALS)")
    st.caption(
        "**Nhóm 261_01**: Nguyễn Thanh Lộc (2311958) • Nguyễn Đinh Nhật Quang (2470068) • Nguyễn Văn Tâm (2570358) "
        "| **GVHD**: GS. TS. Thoại Nam – TS. Lê Thanh Vân"
    )

    cfg = load_config("prod")
    topn_path = PROJECT_ROOT / cfg["paths"]["topn_parquet"]
    movies_path = PROJECT_ROOT / cfg["paths"]["movies_parquet"]
    ratings_path = PROJECT_ROOT / cfg["paths"]["ratings_parquet"]
    popular_path = PROJECT_ROOT / cfg["paths"].get("popular_parquet", "data/output/popular_movies.parquet")

    if not topn_path.exists() or not movies_path.exists():
        st.warning(
            "Chưa có dữ liệu thực thi trong `data/lake/` và `data/output/`. "
            "Vui lòng chạy `python run_pipeline.py --env prod` trước khi mở demo."
        )
    else:
        recs_df = _load_topn(str(topn_path))
        movies_df = _load_movies(str(movies_path))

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
                    _load_popular(str(popular_path))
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
                user_ratings_df = (
                    _load_user_ratings(str(ratings_path), user_id)
                    if ratings_path.exists()
                    else pd.DataFrame()
                )
                if not user_ratings_df.empty:
                    user_hist = (
                        user_ratings_df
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


if __name__ == "__main__":
    main()
