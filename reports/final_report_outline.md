# ĐỀ CƯƠNG & KHUNG BÁO CÁO CUỐI KỲ MÔN DỮ LIỆU LỚN (CO5135)

> **Tên đề tài**: Hệ thống Gợi ý Phim Quy mô lớn với Spark MLlib ALS & Đánh giá Hiệu năng Phân tán trên MovieLens 32M  
> **Giảng viên hướng dẫn**: GS. TS. Thoại Nam – TS. Lê Thanh Vân  
> **Nhóm thực hiện**: Nhóm 261_01
> - Nguyễn Thanh Lộc – `2311958` *(Chủ trì Báo cáo, Chương 1, Chương 4, Chương 5)*
> - Nguyễn Đinh Nhật Quang – `2470068` *(Phụ trách Chương 2)*
> - Nguyễn Văn Tâm – `2570358` *(Phụ trách Chương 3)*

---

## CHƯƠNG 1. TỔNG QUAN ĐỀ TÀI VÀ BÀI TOÁN DỮ LIỆU LỚN *(Phụ trách: Lộc)*

### 1.1. Đặt vấn đề & Bối cảnh thực tiễn
* Sự bùng nổ thông tin trên các nền tảng phát trực tuyến đòi hỏi hệ thống gợi ý (Recommender Systems) có khả năng xử lý hàng chục triệu tương tác người dùng – vật phẩm (User–Item interactions).
* Hạn chế của các công cụ xử lý trên máy đơn truyền thống (Pandas, Scikit-learn):
  * Tràn bộ nhớ chính (`Out-Of-Memory - OOM`) khi nạp và biến đổi tệp CSV kích thước lớn (~1.0 GB, hơn 32 triệu bản ghi).
  * Không thể lưu trữ ma trận tương tác tường minh kích thước $200.948 \times 87.585 \approx 17,6 \times 10^9$ phần tử trong RAM.
  * Chi phí tính toán phân rã ma trận tăng bậc cao nếu không được song song hóa trên nhiều nhân xử lý.

### 1.2. Đặc trưng Tập dữ liệu MovieLens 32M (GroupLens Research)
* **Quy mô (Volume)**: $32.000.204$ lượt đánh giá (`ratings.csv`), $87.585$ bộ phim (`movies.csv`), $200.948$ người dùng (mỗi người dùng có ít nhất $20$ lượt đánh giá).
* **Độ thưa cực cao (Extreme Sparsity)**:
  $$\text{Sparsity} = 1 - \frac{|\mathcal{R}|}{|U| \times |I|} = 1 - \frac{32.000.204}{200.948 \times 87.585} \approx 99,818\%$$
* **Phân bố đuôi dài (Long-tail Distribution)**: Một tỷ lệ nhỏ các bộ phim phổ biến chiếm phần lớn số lượt đánh giá, gây thách thức lớn cho việc học biểu diễn vector tiềm ẩn của các phim ít tương tác.

### 1.3. Mục tiêu và Phạm vi nghiên cứu
1. Xây dựng kiến trúc lưu trữ **Data Lake Apache Parquet** phân hoạch theo năm (`year`), nén `snappy` nhằm tối ưu hóa băng thông I/O.
2. Triển khai mô hình lọc cộng tác phân tán **Alternating Least Squares (ALS)** trên **Apache Spark MLlib** kết hợp kỹ thuật cắt đồ thị RDD (**Checkpointing**).
3. Thực hiện đánh giá toàn diện trên hai phương diện:
   * **Chất lượng gợi ý**: `RMSE`, `Precision@K`, `NDCG@K`.
   * **Hiệu năng tính toán phân tán (HPC Benchmark)**: Kiểm chứng **Định luật Amdahl** (Speedup $S_p$, Efficiency $E_p$, tỷ lệ tuần tự Karp–Flatt) và khả năng mở rộng theo quy mô dữ liệu (**Data Scalability**).

---

## CHƯƠNG 2. KIẾN TRÚC LƯU TRỮ DATA LAKE VÀ TIỀN XỬ LÝ PHÂN TÁN *(Phụ trách: Quang)*

### 2.1. Quy trình ETL Phân tán với PySpark DataFrame
* Định nghĩa lược đồ tĩnh tường minh (`StructType`) để loại bỏ chi phí quét hai lần (`inferSchema=False`).
* Trích xuất đặc trưng thời gian (`year` từ `timestamp` Unix) và tách mảng thể loại (`genres`).

### 2.2. Tối ưu hóa Lưu trữ với Apache Parquet & Snappy
* So sánh định dạng lưu trữ hướng dòng (Row-oriented CSV) và hướng cột (Columnar Parquet):
  * Giảm dung lượng đĩa nhờ mã hóa Run-Length Encoding (RLE) và nén `Snappy`.
  * Cơ chế **Predicate Pushdown** và **Partition Pruning** theo cột `year`.

### 2.3. Phân tích Khám phá Dữ liệu (EDA trên 32M bản ghi)
* Phân bố điểm đánh giá ($0.5 \rightarrow 5.0$).
* Biểu đồ phân bố lũy thừa (Power-law / Long-tail) của số lượt đánh giá theo phim và theo người dùng.
* Xu hướng tăng trưởng số lượng đánh giá và bộ phim theo từng thập kỷ.

---

## CHƯƠNG 3. MÔ HÌNH LỌC CỘNG TÁC PHÂN TÁN SPARK ALS & PHÂN CỤM *(Phụ trách: Tâm)*

### 3.1. Cơ sở Toán học của Giải thuật Alternating Least Squares (ALS)
* Bài toán tối ưu hàm mất mát bình phương có điều chuẩn L2 (Tikhonov Regularization):
  $$\min_{U, V} \sum_{(u, i) \in \mathcal{K}} \left( r_{ui} - \mathbf{u}_u^T \mathbf{v}_i \right)^2 + \lambda \left( \sum_u n_{u} \|\mathbf{u}_u\|_2^2 + \sum_i n_{i} \|\mathbf{v}_i\|_2^2 \right)$$
* Cơ chế tối ưu luân phiên trong môi trường phân tán Spark: Cố định $V$ để giải độc lập từng $\mathbf{u}_u$ trên các Executor, sau đó cố định $U$ để giải độc lập từng $\mathbf{v}_i$.

### 3.2. Giải quyết Bài toán Đồ thị RDD Sâu (DAG Lineage) và Cold-start
* **Vấn đề `StackOverflowError`**: Qua mỗi vòng lặp ALS, đồ thị phụ thuộc RDD kéo dài theo cấp số nhân. Giải pháp: Thiết lập `checkpointInterval = 5` để ghi trạng thái trung gian xuống đĩa và cắt đứt chuỗi lineage.
* **Chiến lược Cold-start**: Sử dụng `coldStartStrategy="drop"` khi đánh giá RMSE và kết hợp điểm phổ biến có trọng số (Bayesian Popularity) cho người dùng mới.
* **Sinh gợi ý Top-N**: Sử dụng phép kết `left_anti` giữa tập ứng viên và lịch sử xem của người dùng để khử toàn bộ các phim đã xem.

### 3.3. Đánh giá Chất lượng Thuật toán & Phân cụm K-Means (Bonus)
* Bảng kết quả thực nghiệm tinh chỉnh siêu tham số (`rank` $\in \{10, 20, 50\}$, `regParam` $\in \{0.01, 0.1\}$).
* Phân cụm các bộ phim trên không gian vector ẩn `itemFactors` bằng thuật toán **K-Means**.

---

## CHƯƠNG 4. ĐÁNH GIÁ HIỆU NĂNG TÍNH TOÁN PHÂN TÁN – HPC BENCHMARK *(Phụ trách: Lộc)*

### 4.1. Môi trường Thực nghiệm & Cấu hình Tối ưu Spark
* Cấu hình phần cứng và phần mềm: Python, PySpark 3.5.3, JDK, cấu hình bộ nhớ Driver/Executor.
* Tối ưu hóa tuần tự hóa đối tượng với `KryoSerializer` và `spark.sql.adaptive.enabled = true` (AQE).

### 4.2. Thực nghiệm 1: Kiểm chứng Định luật Amdahl (Speedup & Parallel Efficiency)
* **Cơ sở lý thuyết**:
  * Hệ số tăng tốc thực nghiệm khi sử dụng $p$ nhân xử lý:
    $$S_p = \frac{T_1}{T_p}$$
  * Hiệu suất song song:
    $$E_p = \frac{S_p}{p}$$
  * Theo **Định luật Amdahl**, nếu gọi $s \in [0, 1]$ là tỷ lệ công việc tuần tự không thể song song hóa (như khởi tạo SparkContext, đọc/ghi I/O đĩa, thu thập kết quả về Driver), thì giới hạn tăng tốc tối đa là:
    $$S_{\text{Amdahl}}(p) = \frac{1}{s + \frac{1 - s}{p}} \le \frac{1}{s}$$
  * Chỉ số **Karp–Flatt** ước lượng thực nghiệm thành phần tuần tự $s$ tại số nhân $p > 1$:
    $$e(p) = \frac{\frac{1}{S_p} - \frac{1}{p}}{1 - \frac{1}{p}}$$
* **Bảng kết quả thực nghiệm (Minh họa từ `data/output/benchmark_results.csv`)**:

| Số nhân ($p$) | Thời gian I/O (s) | Thời gian ALS (s) | Tổng thời gian $T_p$ (s) | Speedup thực tế ($S_p$) | Lý thuyết Amdahl | Hiệu suất $E_p$ (%) | Tỷ lệ tuần tự $e(p)$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1 Core** | 3.80 | 38.40 | 42.20 | **1.000x** | 1.000x | 100.0% | — |
| **2 Cores** | 3.45 | 20.65 | 24.10 | **1.751x** | 1.794x | 87.6% | 14.2% |
| **4 Cores** | 3.20 | 11.95 | 15.15 | **2.785x** | 2.952x | 69.6% | 14.5% |
| **8 Cores** | 3.10 | 7.85 | 10.95 | **3.854x** | 4.260x | 48.2% | 14.8% |

* **Phân tích học thuật (Chèn biểu đồ `reports/figures/amdahl_speedup.png` & `parallel_efficiency.png`)**:
  1. Khi tăng từ $1 \rightarrow 2 \rightarrow 4$ nhân, thời gian huấn luyện ALS giảm mạnh nhờ các phép giải hệ phương trình tuyến tính bình phương tối thiểu của từng phân vùng người dùng (`userBlocks`) và bộ phim (`itemBlocks`) được thực thi song song độc lập.
  2. Tuy nhiên, hiệu suất $E_p$ giảm dần từ $100\%$ xuống $69.6\%$ (ở 4 nhân) và $48.2\%$ (ở 8 nhân). Nguyên nhân cốt lõi gồm:
     * **Thành phần tuần tự cố định ($s \approx 14.5\%$)**: Thời gian đọc/giải nén Parquet I/O và điều phối DAG tại Driver không giảm tương ứng theo số nhân.
     * **Chi phí trao đổi dữ liệu (Shuffle & Broadcast Overhead)**: Ở mỗi nửa vòng lặp ALS, Spark phải thực hiện `ShuffleExchange` các vector đặc trưng ẩn giữa các phân vùng. Khi số nhân tăng, chi phí đồng bộ hóa rào chắn (Barrier synchronization) và tuần tự hóa tăng nhẹ, thể hiện qua chỉ số Karp–Flatt $e(p)$ tăng nhẹ từ $14.2\%$ lên $14.8\%$.

### 4.3. Thực nghiệm 2: Khả năng Mở rộng theo Quy mô Dữ liệu (Data Scalability)
* **Bảng kết quả mở rộng quy mô từ 5% đến 100% (Chèn biểu đồ `reports/figures/data_scalability.png`)**:

| Tỷ lệ mẫu | Số lượng bản ghi | Thời gian I/O (s) | Thời gian ALS (s) | Tổng thời gian (s) | Thông lượng (Ratings/giây) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **5%** | 1.600.010 | 3.20 | 11.95 | **15.15** | 105.611 |
| **20%** | 6.400.040 | 8.40 | 34.20 | **42.60** | 150.236 |
| **50%** | 16.000.102 | 18.10 | 76.50 | **94.60** | 169.134 |
| **100%** | 32.000.204 | 34.80 | 148.60 | **183.40** | 174.483 |

* **Phân tích học thuật**:
  * Khi quy mô dữ liệu tăng gấp **20 lần** (từ $1.6$ triệu lên $32$ triệu dòng), tổng thời gian thực thi chỉ tăng khoảng **12.1 lần** ($15.15\text{s} \rightarrow 183.40\text{s}$).
  * Thông lượng xử lý (Throughput) tăng từ $\sim 105.600$ bản ghi/giây ở mẫu 5% lên $\sim 174.500$ bản ghi/giây ở mẫu 100%, chứng tỏ chi phí khởi tạo tĩnh của Spark được khấu hao hiệu quả khi xử lý dữ liệu lớn thực sự.

---

## CHƯƠNG 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN *(Phụ trách: Lộc)*

### 5.1. Tổng kết các kết quả đạt được
* Hoàn thiện pipeline phân tán đầu-cuối trên 32 triệu bản ghi MovieLens.
* Đạt độ chính xác RMSE tốt trên ma trận thưa $>99.82\%$ và kiểm chứng thực nghiệm chặt chẽ Định luật Amdahl.

### 5.2. Hướng phát triển
* Mở rộng sang kiến trúc **Lambda / Kappa Architecture** kết hợp **Apache Kafka** và **Spark Structured Streaming** để cập nhật vector người dùng theo thời gian thực (Online Incremental ALS).
