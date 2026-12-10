# Kịch bản thuyết trình Seminar: Phần B, ALS phân tán (Nguyễn Văn Tâm)

**Thời lượng:** khoảng 7 phút, 8 slide (từ slide "Phần B: ALS phân tán" tới slide "Giao thức đánh giá không rò rỉ dữ liệu").
**File slide:** `parts/b-als.tex`.

Quy ước trong kịch bản:

* Chữ thường là lời nói.
* **[Chỉ vào ...]** là gợi ý thao tác khi quay.
* *(0:50)* là thời lượng gợi ý cho slide đó.

---

## Slide 1. Phần B: ALS phân tán *(0:10)*

Cảm ơn Quang. Ở phần A, nhóm đã thấy dữ liệu được lưu và đọc như thế nào trên Spark. Phần B này em sẽ trình bày thuật toán chạy trên tầng dữ liệu đó: ALS phân tán, và cách đánh giá một hệ gợi ý cho đúng.

---

## Slide 2. ALS WR: mỗi vector là một bài toán con *(0:50)*

ALS WR do Zhou và cộng sự ở HP Labs đề xuất năm 2008, và Spark MLlib cài đặt đúng theo cách này.

**[Chỉ vào công thức]** Ý tưởng là: khi giữ cố định ma trận phim Q, vector của từng người dùng x được tìm riêng, bằng một bài toán nhỏ. Q x là các hàng của Q ứng với những phim người dùng x đã chấm, r x là các điểm tương ứng. Bài toán này chính là một hồi quy ridge (ridge regression) kích thước k, với k là số chiều của vector.

**[Chỉ vào ô n x]** Điểm đặc biệt nằm ở hệ số phạt: nó được nhân thêm n x, là số lượt đánh giá của người dùng đó. Nghĩa là vector nào có nhiều dữ liệu thì bị phạt mạnh hơn tương ứng. Nhờ vậy một giá trị lambda dùng chung được cho cả người chỉ chấm 20 phim lẫn người chấm 20 nghìn phim. Theo Zhou và cộng sự, với cách đặt trọng số này, chất lượng mô hình vẫn tăng khi tăng rank.

Trong MLlib, tham số regParam chính là lambda này. Vì đã nhân với n x nên giá trị tốt thường khá nhỏ, khoảng 0,01 tới 0,1.

---

## Slide 3. Vòng lặp ALS và nghiệm đóng *(1:00)*

**[Chỉ vào công thức bên trái]** Bài toán con ở slide trước có nghiệm đóng (closed form solution): chỉ cần dựng một ma trận k nhân k, cộng lambda nhân n x vào đường chéo, rồi giải một hệ phương trình tuyến tính. Đổi vai trò cho nhau, khi giữ cố định P thì mỗi vector phim q i cũng có nghiệm đóng tương tự, với n i là số lượt đánh giá của phim.

**[Chỉ vào khung Vòng lặp ALS]** Từ đó ta có vòng lặp ALS: khởi tạo Q ngẫu nhiên, cố định Q để giải mọi vector người dùng, rồi cố định P để giải mọi vector phim, lặp lại tới maxIter. Em muốn nhấn mạnh hai chữ **độc lập**: trong mỗi nửa vòng, các vector không phụ thuộc vào nhau. Đây chính là lý do ALS song song hóa được.

Mỗi nửa vòng giải chính xác một bài toán con, nên giá trị hàm mất mát không bao giờ tăng, tức là hội tụ đơn điệu.

Về chi phí: dựng các ma trận k nhân k tốn khoảng |R| nhân k bình phương, còn giải các hệ tốn m cộng n nhân k mũ 3. Vậy khi rank tăng, thời gian tăng rất nhanh.

---

## Slide 4. Vì sao ALS hợp với mô hình thực thi của Spark? *(0:50)*

Slide này nối các tính chất toán học của ALS với các khái niệm thực thi Spark mà Quang đã trình bày ở phần A. **[Đọc lần lượt từng dòng của bảng]**

Thứ nhất, các vector trong một nửa vòng độc lập, nên mỗi khối người dùng hoặc khối phim trở thành một task, không cần khóa hay đồng bộ bên trong nửa vòng.

Thứ hai, mỗi nửa vòng là một bước tính trọn vẹn, nên nó khớp với một stage của Spark; ranh giới giữa hai nửa vòng chính là một lần shuffle.

Thứ ba, ALS thường hội tụ sau khoảng 10 vòng, nên số stage và số lần đồng bộ trên driver ít.

Thứ tư, mỗi bước giải chính xác, không phải dò độ dài bước, nên chỉ còn ba siêu tham số (hyperparameter): rank, regParam và maxIter.

Thứ năm, chi phí mỗi vector là k mũ 3, nên khi rank lớn, phần tính toán song song chiếm ưu thế so với chi phí điều phối.

Cuối cùng, ta có thể tính gộp Q chuyển vị nhân Q cho mọi người dùng, điều này mở đường cho dữ liệu ngầm mà em sẽ nói ở slide sau.

---

## Slide 5. ALS theo khối (block ALS) trong Spark MLlib *(1:00)*

Câu hỏi tiếp theo là: trên nhiều nút, vector được gửi qua lại như thế nào cho tiết kiệm?

**[Chỉ vào sơ đồ]** MLlib chia người dùng và phim thành các khối, mỗi khối là một phân vùng (partition). Trước khi lặp, MLlib dựng sẵn hai bảng định tuyến. Bảng out block trả lời câu hỏi: vector của tôi cần gửi tới những khối nào. Bảng in block trả lời: tôi sẽ nhận những vector nào, và chúng khớp với lượt đánh giá nào.

**[Chỉ vào các mũi tên]** Như sơ đồ, vector của người dùng x chỉ được gửi tới những khối phim có chứa phim mà x đã chấm, chứ không gửi tới tất cả.

Mỗi nửa vòng gồm một lần shuffle để gửi vector, sau đó mỗi khối tự dựng và giải các hệ k nhân k của mình. Lượng dữ liệu shuffle tỉ lệ với k và với số cặp người dùng, khối phim. Vì vậy rank lớn thì vừa tính lâu hơn, vừa phải trao đổi nhiều dữ liệu hơn. Các tham số liên quan là numUserBlocks, numItemBlocks và checkpointInterval.

---

## Slide 6. ALS cho phản hồi ngầm (implicit feedback) *(0:50)*

MovieLens là dữ liệu chấm điểm tường minh. Nhưng phần lớn hệ thống thật chỉ có lượt xem, lượt nghe, lượt mua. Dữ liệu này không có khái niệm "không thích", và một ô trống chỉ mang thông tin yếu chứ không phải là thiếu.

**[Chỉ vào công thức]** Hu, Koren và Volinsky năm 2008 tách thành hai đại lượng: sở thích p x i, bằng 1 nếu có tương tác, và độ tin cậy c x i bằng 1 cộng alpha nhân r x i. Tương tác càng nhiều thì càng tin là người dùng thích.

Vấn đề là tổng bây giờ chạy trên mọi cặp người dùng và phim, tức là hàng tỷ ô. **[Chỉ vào đẳng thức thứ hai]** ALS vẫn làm được nhờ một mẹo: tách Q chuyển vị C x Q thành Q chuyển vị Q, tính một lần cho mọi người dùng, cộng với phần chỉ chạy trên các ô khác 0. Trong MLlib chỉ cần bật implicitPrefs bằng True và chỉnh tham số alpha.

---

## Slide 7. Đánh giá Top N bằng NDCG *(1:00)*

Có mô hình rồi, câu hỏi là làm sao biết danh sách gợi ý có tốt không.

**[Chỉ vào công thức NDCG]** Nhóm dùng NDCG tại K. Độ đo này thưởng nhiều hơn cho phim đúng nằm ở vị trí cao, và được chuẩn hóa theo danh sách lý tưởng, nên so sánh được giữa các người dùng có số phim liên quan khác nhau.

Cremonesi và cộng sự năm 2010 chỉ ra một điều quan trọng: mô hình được tối ưu để dự đoán đúng điểm số vẫn có thể xếp hạng kém hơn cả một baseline đơn giản là gợi ý phim phổ biến.

**[Chỉ sang cột phải]** Nhóm gặp đúng hiện tượng này trong mini project. Những phim chỉ có vài lượt đánh giá có vector rất ít bị ràng buộc, nên điểm dự đoán cao bất thường và chiếm đầu Top N. Cách xử lý là chỉ giữ ứng viên có số lượt đánh giá từ m trở lên, với m là phân vị 90 phần trăm, và lấy dư N cộng 1000 ứng viên trước khi lọc. Còn với người dùng chưa có lịch sử, nhóm xếp hạng theo Bayesian Popularity: điểm của phim ít lượt đánh giá bị kéo về trung bình chung C.

Điều em muốn nhấn mạnh: hiện tượng này chỉ lộ ra khi đánh giá bằng độ đo xếp hạng, nếu chỉ nhìn sai số dự đoán điểm thì sẽ không thấy.

---

## Slide 8. Giao thức đánh giá không rò rỉ dữ liệu *(0:40)*

Cuối cùng là giao thức đánh giá.

**[Chỉ vào cột trái]** Khi chọn mô hình, dữ liệu được chia thành tập huấn luyện (training set), tập kiểm định (validation set) và tập kiểm thử (test set). Lưới rank nhân lambda chỉ được chấm trên tập kiểm định, tập kiểm thử chỉ dùng một lần ở cuối. Mỗi cấu hình trong lưới là một job Spark độc lập, nên có thể tách tiến trình để tệp shuffle của cấu hình trước được dọn sạch.

**[Chỉ vào cột phải]** Khi đánh giá xếp hạng, nhóm loại các phim người dùng đã xem trong tập huấn luyện bằng phép kết left anti, chạy phân tán, không thu dữ liệu về driver. Nhóm lấy mẫu theo người dùng chứ không lấy mẫu phim ứng viên, vì theo Krichene và Rendle năm 2020, lấy mẫu phim làm sai lệch độ đo. Và mọi phương pháp được so trên cùng tập người dùng, cùng mẫu số.

Tóm lại phần B: thuật toán tốt mà giao thức đánh giá sai thì kết luận vẫn sai. Em xin chuyển sang phần C, Lộc sẽ trình bày cách đánh giá hiệu năng song song của chính job ALS này.

---

## Gợi ý khi quay

1. Nói chậm ở slide 3 (vòng lặp ALS) và slide 5 (ALS theo khối): đây là hai ý chính của phần B.
2. Không cần đọc công thức từng ký hiệu; chỉ vào và nói ý nghĩa.
3. Câu chuyển giao ở đầu và cuối phần nên nói đúng tên người trước (Quang) và người sau (Lộc).
4. Tổng thời gian khoảng 6 phút 20 giây tới 7 phút; nếu quá giờ, rút gọn slide 4 bằng cách chỉ đọc 3 dòng đầu của bảng.
