# Slide Seminar

**Hệ thống Gợi ý Quy mô lớn trên Apache Spark & Đánh giá Hiệu năng Tính toán Phân tán.**

Slide này dùng cho **seminar**, khác với slide mini-project (`../miniproject-slides/`):

| | Seminar (thư mục này) | Mini-project (`../miniproject-slides/`) |
|---|---|---|
| Mục đích | Trình bày **chủ đề**: kiến thức nền, kỹ thuật, so sánh các hướng tiếp cận | Báo cáo **việc nhóm đã làm**: pipeline, cài đặt, kết quả thực nghiệm |
| Nội dung chính | Spark (RDD, DAG, Catalyst, AQE, Parquet); lọc cộng tác, ALS phân tán, implicit feedback, cold-start, độ đo; Amdahl, Gustafson, chi phí phụ trong Spark, cách đo | Dữ liệu MovieLens 32M, ETL, ALS + tuning, Top-N, cold-start, Speedup / Data Scaling của nhóm, demo |
| Số liệu thực nghiệm | Không (chỉ đồ thị lý thuyết từ công thức) | Có |
| Video | Video seminar riêng | Video mini-project riêng |

## Link video seminar

- **Video trình bày seminar:** _(dán link sau khi quay, ví dụ YouTube / Google Drive)_

## Phân công trình bày (khoảng 20 phút, mỗi người một lượt)

| Người trình bày | File | Nội dung | Thời lượng |
|---|---|---|---|
| A, Nguyễn Đinh Nhật Quang | `main.tex` (tiêu đề, giới thiệu), `parts/a-spark.tex` | Vì sao cần xử lý phân tán, MapReduce và Spark, RDD và lineage, mô hình thực thi, DataFrame/Catalyst/AQE, Parquet | 6:00 |
| B, Nguyễn Văn Tâm | `parts/b-recsys.tex` | Các hướng gợi ý, CF láng giềng và phân rã ma trận, SGD và ALS, ALS phân tán trong MLlib, implicit ALS, cold-start và thiên lệch độ phổ biến, độ đo đánh giá | 7:00 |
| C, Nguyễn Thanh Lộc | `parts/c-hpc.tex`, `main.tex` (tổng kết) | Thước đo hiệu năng, Amdahl, Gustafson, chi phí phụ trong Spark, phương pháp đo; tóm tắt, liên hệ mini-project, tài liệu tham khảo | 6:00 + 1:00 |

Mỗi người chỉ sửa file phần của mình. Ghi chú cho người nói nằm trong `\note{...}` ở mỗi khung.

## Build

```sh
make        # main.pdf (latexmk + XeLaTeX)
make watch  # tự build lại khi lưu
```

Giao diện dùng chung `../miniproject-slides/preamble.tex` (Beamer Boadilla màu HCMUT, logo BK);
logo lấy từ `../miniproject-report/images/`. Đồ thị Amdahl / Gustafson vẽ bằng pgfplots từ công thức.
