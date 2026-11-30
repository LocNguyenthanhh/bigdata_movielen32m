"""Kiểm thử đơn vị (Unit tests) cho các hàm toán học HPC, ETL edge-cases, Plot guard & Demo helpers."""

import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.benchmarks.metrics_math import (
    amdahl_speedup,
    estimate_sequential_fraction,
    gustafson_speedup,
    upsert_benchmark_rows,
)
from src.benchmarks.plot_benchmarks import plot_benchmark_results
from src.demo.app_demo import extract_ranking_metric, has_matching_genre
from src.etl.csv_to_parquet import RELEASE_YEAR_REGEX, extract_release_year


# ---------------------------------------------------------------------------
# 1. Kiểm thử toán học HPC: Karp-Flatt, Amdahl, Gustafson
# ---------------------------------------------------------------------------
def test_karp_flatt_edge_and_normal_cases():
    assert estimate_sequential_fraction(1.0, 1) is None
    assert estimate_sequential_fraction(2.0, 0) is None
    assert estimate_sequential_fraction(0.0, 4) is None
    assert estimate_sequential_fraction(-1.5, 4) is None

    # Trường hợp bình thường: p=4, S_4=2.8 -> e(4) = (1/2.8 - 0.25) / 0.75
    e_normal = estimate_sequential_fraction(2.8, 4)
    assert e_normal is not None
    assert math.isclose(e_normal, (1.0 / 2.8 - 0.25) / 0.75, rel_tol=1e-6)

    # Trường hợp siêu tuyến tính (super-linear do CPU cache): p=2, S_2=2.1 -> e(2) < 0 (không bị cắt về 0)
    e_super = estimate_sequential_fraction(2.1, 2)
    assert e_super is not None
    assert e_super < 0.0


def test_amdahl_and_gustafson_laws():
    assert amdahl_speedup(1, 0.2) == 1.0
    assert math.isclose(amdahl_speedup(4, 0.2), 1.0 / (0.2 + 0.8 / 4.0), rel_tol=1e-6)
    assert math.isclose(amdahl_speedup(4, 0.0), 4.0, rel_tol=1e-6)
    assert math.isclose(amdahl_speedup(4, 1.0), 1.0, rel_tol=1e-6)

    assert gustafson_speedup(1, 0.2) == 1.0
    assert math.isclose(gustafson_speedup(4, 0.2), 4.0 - 0.2 * 3.0, rel_tol=1e-6)


# ---------------------------------------------------------------------------
# 2. Kiểm thử upsert_benchmark_rows (không trùng lặp, tự dọn dòng mock)
# ---------------------------------------------------------------------------
def test_upsert_benchmark_rows_replaces_stale_and_mock(tmp_path: Path):
    csv_file = tmp_path / "benchmark_results.csv"

    # Ghi trước dữ liệu mock (cả speedup và scaling)
    mock_rows = [
        {"benchmark_type": "speedup", "cores": 1, "total_sec": 99.0, "is_mock": True},
        {"benchmark_type": "scaling", "cores": 4, "total_sec": 88.0, "is_mock": True},
    ]
    upsert_benchmark_rows(csv_file, "speedup", mock_rows)
    df1 = pd.read_csv(csv_file)
    assert len(df1) == 2

    # Ghi đè speedup bằng số liệu thật -> phải xóa toàn bộ mock (kể cả scaling mock)
    real_speedup = [
        {"benchmark_type": "speedup", "cores": 1, "total_sec": 40.0, "is_mock": False},
        {"benchmark_type": "speedup", "cores": 2, "total_sec": 22.0, "is_mock": False},
    ]
    upsert_benchmark_rows(csv_file, "speedup", real_speedup)
    df2 = pd.read_csv(csv_file)
    assert len(df2) == 2
    assert set(df2["benchmark_type"]) == {"speedup"}
    assert not df2["is_mock"].any()

    # Ghi tiếp scaling thật -> giữ nguyên 2 dòng speedup thật, thêm scaling thật
    real_scaling = [{"benchmark_type": "scaling", "cores": 4, "total_sec": 15.0, "is_mock": False}]
    upsert_benchmark_rows(csv_file, "scaling", real_scaling)
    df3 = pd.read_csv(csv_file)
    assert len(df3) == 3
    assert set(df3["benchmark_type"]) == {"speedup", "scaling"}


# ---------------------------------------------------------------------------
# 3. Kiểm thử ETL RELEASE_YEAR_REGEX với các tiêu đề phim phức tạp
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "title, expected_year",
    [
        ("2001: A Space Odyssey (1968)", 1968),
        ("(500) Days of Summer (2009)", 2009),
        ("Title (1999) (2005)", 2005),
        ("Movie With Trailing Space (2020)  ", 2020),
        ("No Year Movie", None),
        ("", None),
        (None, None),
    ],
)
def test_release_year_regex_edge_cases(title, expected_year):
    assert RELEASE_YEAR_REGEX.endswith("$")
    assert extract_release_year(title) == expected_year


# ---------------------------------------------------------------------------
# 4. Kiểm thử helper của Demo Streamlit (metrics & genres edge-cases)
# ---------------------------------------------------------------------------
def test_app_demo_helpers():
    metrics_new = {
        "als_ranking": {"ndcg@10": 0.045},
        "als_filtered_ranking": {"ndcg@10": 0.0942, "precision@10": 0.071},
    }
    assert extract_ranking_metric(metrics_new, "ndcg@10") == 0.0942
    assert extract_ranking_metric(metrics_new, "precision@10") == 0.071

    metrics_fallback = {"als_ranking": {"ndcg@10": 0.055}}
    assert extract_ranking_metric(metrics_fallback, "ndcg@10") == 0.055

    metrics_legacy = {"ndcg_at_10": 0.78}
    assert extract_ranking_metric(metrics_legacy, "ndcg@10") == 0.78
    assert extract_ranking_metric({}, "ndcg@10") is None

    assert has_matching_genre(None, ["Action"]) is False
    assert has_matching_genre(float("nan"), ["Action"]) is False
    assert has_matching_genre(["Action", "Sci-Fi"], ["Sci-Fi"]) is True
    assert has_matching_genre(np.array(["Drama", "Crime"]), ["Crime"]) is True
    assert has_matching_genre(np.array(["Drama", "Crime"]), ["Comedy"]) is False
    assert has_matching_genre(None, []) is True


# ---------------------------------------------------------------------------
# 5. Kiểm thử guard chống tự bịa dữ liệu của plot_benchmarks.py
# ---------------------------------------------------------------------------
def test_plot_benchmarks_refuses_missing_csv_without_mock(tmp_path: Path):
    missing_csv = tmp_path / "does_not_exist.csv"
    out_figs = tmp_path / "figs"
    exit_code = plot_benchmark_results(
        env="dev",
        use_mock=False,
        out_dir=out_figs,
        csv_path_override=missing_csv,
    )
    assert exit_code == 1
    assert not (out_figs / "amdahl_speedup.png").exists()


def test_plot_benchmarks_with_mock_generates_into_temp_dir(tmp_path: Path):
    out_figs = tmp_path / "mock_figs"
    exit_code = plot_benchmark_results(
        env="dev",
        use_mock=True,
        out_dir=out_figs,
    )
    assert exit_code == 0
    assert (out_figs / "amdahl_speedup.png").exists()
    assert (out_figs / "parallel_efficiency.png").exists()
    assert (out_figs / "data_scalability.png").exists()
