# Kịch bản thuyết trình Mini project: Phần B, Mô hình gợi ý ALS (Nguyễn Văn Tâm)

**Thời lượng:** khoảng 4 phút, 8 slide (từ slide "Phần B: Mô hình gợi ý ALS" tới slide "Mở rộng: KMeans trên itemFactors").
**File slide:** `parts/b-model.tex`. **Số liệu:** `reports/results/tam/`.

Quy ước trong kịch bản:

* Chữ thường là lời nói.
* **[Chỉ vào ...]** là gợi ý thao tác khi quay.
* *(0:30)* là thời lượng gợi ý cho slide đó.

---

## Slide 1. Phần B: Mô hình gợi ý ALS *(0:05)*

Cảm ơn Quang. Sau khi dữ liệu đã nằm trong Data Lake, phần của em là xây dựng mô hình gợi ý bằng Spark MLlib ALS và đánh giá chất lượng của nó.

---

## Slide 2. Phân rã ma trận với ALS *(0:30)*

**[Chỉ vào công thức]** Mô hình học cho mỗi người dùng và mỗi phim một vector ẩn, sao cho tích của hai vector xấp xỉ điểm đánh giá. Rank là số chiều của vector, lambda là hệ số điều chuẩn.

ALS giải bằng cách luân phiên: cố định phim để giải người dùng, rồi cố định người dùng để giải phim. Mỗi bước có nghiệm đóng, và mỗi người dùng được cập nhật độc lập, nên Spark song song hóa rất tự nhiên. Nhóm bật checkpoint mỗi 5 vòng để tránh lỗi tràn ngăn xếp, và chạy 10 vòng lặp.

---

## Slide 3. E1: Tinh chỉnh siêu tham số *(0:35)*

Trước hết em nói về dữ liệu chạy thực nghiệm. Máy của nhóm thiếu dung lượng ổ đĩa để huấn luyện ALS trên đủ 32 triệu dòng, nên phần mô hình dùng mẫu 25 phần trăm người dùng, tức khoảng 8 triệu lượt đánh giá của hơn 50 nghìn người dùng.

**[Chỉ vào biểu đồ]** Nhóm thử 6 cấu hình rank và regParam, chấm bằng RMSE trên tập kiểm định. Đường màu xanh là lambda bằng 0,01: rank càng lớn thì RMSE càng tăng, đó là dấu hiệu quá khớp. Đường màu cam là lambda bằng 0,1: rank càng lớn thì RMSE càng giảm, vì đã có điều chuẩn đủ mạnh.

Cấu hình tốt nhất là rank 50, RMSE 0,8067, nhưng mất tới 108 giây. Nhóm chọn rank 20 với lambda 0,1: RMSE 0,8099, chỉ kém 0,4 phần trăm mà nhanh hơn khoảng 2,5 lần.

---

## Slide 4. Sinh Top 20 và vấn đề phim ít đánh giá *(0:30)*

Để sinh gợi ý, nhóm lấy dư ứng viên từ ALS, loại các phim người dùng đã xem bằng phép kết left anti chạy phân tán, rồi giữ 20 phim đầu.

**[Chỉ vào dòng Vấn đề]** Khi chạy trên dữ liệu thật, nhóm phát hiện một vấn đề. ALS được tối ưu để dự đoán đúng điểm, chứ không phải để xếp hạng. Những phim chỉ có vài lượt đánh giá có vector ít bị ràng buộc, nên điểm dự đoán cao bất thường, thậm chí vượt cả 5 điểm, và chiếm hết đầu danh sách.

Cách xử lý là chỉ gợi ý những phim có số lượt đánh giá từ m trở lên, với m là phân vị 90 phần trăm. Trên dữ liệu thật, m bằng 99 lượt, còn lại khoảng 6.300 phim hợp lệ.

---

## Slide 5. E2: Chất lượng gợi ý *(0:45)*

**[Chỉ vào bảng]** Đây là kết quả trên 5.000 người dùng, cả ba phương pháp dùng cùng tập người dùng.

RMSE của ALS trên tập kiểm thử là 0,8109, nằm trong khoảng mà các nghiên cứu chuẩn báo cáo cho Spark ALS trên MovieLens.

Nhưng nhìn sang độ đo xếp hạng: ALS thô cho Precision và NDCG đều bằng 0, tức là không trúng phim nào trong Top 20. Đây chính là vấn đề phim ít đánh giá em vừa nói. Sau khi lọc, NDCG tại 10 lên 0,0471, và NDCG tại 20 đạt 0,0633, khoảng 90 phần trăm so với baseline gợi ý phim phổ biến.

**[Chỉ vào cột Độ phủ]** Baseline phổ biến vẫn nhỉnh hơn một chút ở K nhỏ, nhưng nó đưa cùng một danh sách cho tất cả mọi người, nên độ phủ danh mục chỉ 0,11 phần trăm. ALS có lọc phủ 2,45 phần trăm, gấp khoảng 22 lần, nghĩa là gợi ý đa dạng và cá nhân hóa hơn nhiều.

Bài học ở đây: RMSE tốt chưa chắc xếp hạng tốt, phải đánh giá bằng NDCG và luôn so với baseline.

---

## Slide 6. Cold start: Bayesian Popularity *(0:30)*

Với người dùng chưa có lịch sử, nhóm dùng Bayesian Popularity. **[Chỉ vào công thức]** Điểm của mỗi phim được kéo về trung bình chung C bằng 3,54, với mức kéo phụ thuộc vào số lượt đánh giá so với m bằng 98.

**[Chỉ vào bảng bên phải]** Ví dụ, Planet Earth II có điểm trung bình 4,49 nhưng chỉ 375 lượt, nên bị kéo xuống 4,29. Còn Shawshank Redemption có hơn 20 nghìn lượt nên gần như giữ nguyên.

Trên tập kiểm thử không có người dùng mới nào, vì mỗi người trong MovieLens đều có ít nhất 20 đánh giá; chỉ 0,31 phần trăm dòng có phim mới. Nhưng trong thực tế người dùng mới rất thường gặp, nên bảng này vẫn cần cho trang khởi đầu của demo.

---

## Slide 7. Ví dụ gợi ý cho một người dùng *(0:20)*

**[Chỉ vào cột trái]** Người dùng số 2 chấm 5 điểm cho các phim gia đình, hoạt hình và hài lãng mạn năm 1995 như Babe, Pocahontas, Clueless.

**[Chỉ vào cột phải]** ALS gợi ý The Sound of Music, phim hoạt hình For the Birds của Pixar, Secretariat, đều bám theo gu gia đình và lãng mạn. Tuy vậy mô hình vẫn có xu hướng ưu tiên một số phim tài liệu điểm cao như Blue Planet II.

---

## Slide 8. Mở rộng: KMeans trên itemFactors *(0:20)*

Phần mở rộng, nhóm phân cụm KMeans trên vector ẩn của khoảng 12 nghìn phim, với k bằng 10. KMeans không hề dùng thông tin thể loại, nhưng các cụm vẫn có ý nghĩa rõ ràng. **[Chỉ vào bảng]** Cụm 0 là phim gia đình như Toy Story và Shrek, cụm 4 là phim hành động bom tấn, cụm 5 là hài lãng mạn, cụm 8 là phim cult như Fargo và Blade Runner.

Điều đó cho thấy ALS học được gu của khán giả chỉ từ hành vi chấm điểm. Em xin chuyển sang phần C, Lộc sẽ trình bày đánh giá hiệu năng phân tán.

---

## Gợi ý khi quay

1. Slide 5 (E2) là slide quan trọng nhất: nói chậm, nhấn vào hai ý "ALS thô bằng 0" và "độ phủ gấp 22 lần".
2. Ở slide 3 nên nói rõ vì sao dùng mẫu 25 phần trăm, để người nghe không thắc mắc khi so với 32 triệu dòng.
3. Tổng thời gian khoảng 3 phút 35 giây tới 4 phút; nếu quá giờ, rút gọn slide 7.
