# Slide Seminar

**ALS phân tán trên Apache Spark: thuật toán, tầng dữ liệu và đánh giá hiệu năng.**

Theo yêu cầu môn học, chủ đề seminar **khác các bài giảng** trên lớp (không có nội dung trùng) và
**lấy từ mini project**: những kỹ thuật nhóm đã dùng khi xây dựng hệ thống gợi ý phim trên MovieLens 32M.

**Nội dung chính**

- **Tầng dữ liệu trên Spark:** DataFrame và Catalyst, cơ chế shuffle, AQE, cấu trúc Parquet, thiết kế
  Data Lake cho học máy, checkpoint và vòng đời tệp shuffle trong thuật toán lặp.
- **ALS phân tán:** ALS WR với bài toán con theo từng vector và hệ số phạt có trọng số, nghiệm đóng, vì sao
  ALS hợp với mô hình thực thi của Spark, ALS theo khối trong Spark MLlib, ALS cho phản hồi ngầm, đánh giá
  Top N bằng NDCG, Bayesian Popularity,
  giao thức đánh giá không rò rỉ dữ liệu.
- **Đánh giá hiệu năng song song:** Giới hạn của Amdahl và Gustafson, định luật mở rộng phổ quát (USL),
  chỉ số Karp Flatt ($e(p) = \alpha + \beta p$), Blocked Time Analysis trên Spark (NSDI 2015),
  nút thắt của ALS trên Spark và giao thức đo tái lập.

## Khác slide mini project như thế nào?

| | Seminar (thư mục này) | Mini project (`../miniproject-slides/`) |
|---|---|---|
| Mục đích | Giải thích kỹ thuật: vì sao và như thế nào | Báo cáo việc nhóm đã làm: pipeline, cài đặt, kết quả |
| Số liệu thực nghiệm | Không (chỉ đồ thị lý thuyết từ công thức) | Có |
| Video | Video seminar riêng | Video mini project riêng |

## Link video seminar

- **Video trình bày seminar:** _(dán link sau khi quay, ví dụ YouTube hoặc Google Drive)_

## Phân công trình bày (khoảng 20 phút, mỗi người một lượt)

| Người trình bày | File | Nội dung | Thời lượng |
|---|---|---|---|
| A, Nguyễn Đinh Nhật Quang | `main.tex` (tiêu đề, bài toán của seminar), `parts/a-data-layer.tex` | DataFrame và Catalyst, shuffle, AQE, Parquet, thiết kế Data Lake, checkpoint | 6:00 |
| B, Nguyễn Văn Tâm | `parts/b-als.tex` | ALS WR, vòng lặp ALS và nghiệm đóng, ALS trên mô hình thực thi Spark, ALS theo khối trong MLlib, ALS cho phản hồi ngầm, đánh giá Top N bằng NDCG, giao thức đánh giá | 7:00 |
| C, Nguyễn Thanh Lộc | `parts/c-hpc.tex`, `main.tex` (tổng kết) | Giới hạn mô hình cổ điển, USL, Karp Flatt, Blocked Time Analysis, nút thắt ALS trên Spark, giao thức đo; tóm tắt, tài liệu tham khảo | 6:00 + 1:00 |

Mỗi người chỉ sửa file phần của mình. Ghi chú cho người nói nằm trong `\note{...}` ở mỗi khung.

## Build

```sh
make        # main.pdf (latexmk + XeLaTeX)
make watch  # tự build lại khi lưu
```

Giao diện dùng chung `../miniproject-slides/preamble.tex` (Beamer Boadilla màu HCMUT, logo BK);
logo lấy từ `../miniproject-report/images/`. Đồ thị USL và Karp Flatt vẽ bằng pgfplots từ công thức.
