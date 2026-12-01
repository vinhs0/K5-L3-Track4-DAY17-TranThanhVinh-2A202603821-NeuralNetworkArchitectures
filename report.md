# Báo cáo Day 17 - Kiến trúc mạng nơ-ron (MNIST, 2 epoch, 55.000 ảnh train)

Mọi số lấy từ `results.csv` (sinh bởi `train.py`); độ chính xác tính theo %. Mean ± std là độ lệch chuẩn mẫu qua seed 0/1/2, khớp `summary.py`.

## 1. MLP và CNN

| Model | Params | val_acc (3 seed) |
|---|---|---|
| raw_mlp | 50.890 | 95,23 ± 0,41 |
| cnn w8-flatten | 9.098 | 98,09 ± 0,16 |

CNN có ít tham số hơn khoảng 5,6 lần nhưng val_acc cao hơn khoảng 2,9 điểm. Nhờ dùng chung kernel, một bộ 3x3 trọng số được trượt trên toàn ảnh: số tham số không phụ thuộc kích thước ảnh, và cùng một bộ phát hiện nét/cạnh được dùng ở mọi vị trí. MLP phải học riêng trọng số cho từng pixel nên tốn tham số và dễ khớp theo vị trí tuyệt đối.

## 2. Xáo pixel (permute, seed 0)

| Model | val_acc trước | val_acc sau | test_acc trước | test_acc sau |
|---|---|---|---|---|
| raw_mlp | 94,82 | 95,28 | 95,52 | 95,86 |
| cnn w8-flatten | 98,20 | 94,52 | 98,47 | 94,92 |

MLP coi mỗi pixel là một đặc trưng độc lập, nên một hoán vị cố định chỉ đổi thứ tự đầu vào: kết quả gần như không đổi (dao động theo seed). CNN dựa vào giả định các pixel gần nhau liên quan với nhau (tính cục bộ); xáo pixel phá vị trí tương đối đó, kernel 3x3 không còn thấy nét liền, nên val_acc giảm khoảng 3,7 điểm và thua MLP trên ảnh đã xáo.

## 3. Các thay đổi ở seed 0

Ngưỡng: val_acc baseline seed 0 = 98,20, trừ 0,5 điểm = **97,7**. Chỉ cấu hình có val_acc >= 97,7 mới được xét.

| Config | val_acc | val_shift4 | params | p95_ms | train_s | Đạt ngưỡng |
|---|---|---|---|---|---|---|
| cnn w8-flatten (baseline) | 98,20 | 61,26 | 9.098 | 0,223 | 16,6 | có |
| cnn aug2 | 97,86 | 91,50 | 9.098 | 0,313 | 16,1 | có |
| cnn gap | 66,22 | 64,84 | 1.418 | 0,208 | 15,6 | không |
| cnn bn | 98,16 | 63,86 | 9.146 | 0,461 | 17,6 | có |
| lstm | 96,82 | 47,62 | 24.714 | 0,191 | 5,2 | không |
| cnn_attn | 97,92 | 88,40 | 15.306 | 0,554 | 21,8 | có |
| vit | 93,42 | 55,82 | 19.594 | 0,846 | 19,4 | không |
| *bn+aug2 (chạy kết hợp)* | 97,86 | 90,16 | 9.146 | 0,241 | 18,7 | có |
| *gap+aug2 (chạy kết hợp)* | 61,96 | 60,24 | 1.418 | 0,207 | 16,6 | không |

Hai dòng in nghiêng là chạy kết hợp, không tính vào 3 thay đổi riêng lẻ bắt buộc. Đạt ngưỡng: baseline, aug2, bn, cnn_attn (và bn+aug2). GAP làm mất thông tin vị trí nên rơi xuống 66%; lstm và vit dưới ngưỡng với chỉ 2 epoch.

So sánh cnn_attn với CNN gốc: cnn_attn có 15.306 tham số (gấp 1,7 lần), p95 0,554 ms (gấp 2,5 lần), train 21,8 s (gấp 1,3 lần), val_acc gần bằng (97,92 so với 98,20) nhưng val_shift4 cao hơn nhiều (88,40 so với 61,26) vì attention tổng hợp thông tin toàn cục nên ít phụ thuộc vị trí chính xác. Cái giá là chậm hơn và nặng hơn. aug2 đạt độ bền dịch chuyển tương đương (91,50) mà không tăng tham số hay độ trễ đáng kể, chỉ giảm val_acc 0,34 điểm. lstm train nhanh nhất (5,2 s) nhưng đọc từng hàng nên rất nhạy với dịch ngang (val_shift4 47,62); vit có p95 cao nhất (0,846 ms) và chưa hội tụ sau 2 epoch (93,42). Cả hai kém CNN ở ngân sách 2 epoch.

## 4. Cấu hình chọn

**`cnn` config `w8-flatten-aug2`** (`python train.py --model cnn --augment 2`). Lý do: trong các cấu hình đạt ngưỡng val_acc ở seed 0, đây là cấu hình có val_shift4 cao nhất (91,50, so với bn+aug2 90,16 và cnn_attn 88,40); chọn chỉ dựa vào val, không dùng test_acc. Sau đó chạy thêm seed 1 và 2. Khoảng cách với bn+aug2 ở seed 0 (1,34 điểm) chỉ cỡ 1 std của aug2 qua 3 seed (1,20), nên lợi thế so với bn+aug2 còn yếu; aug2 được giữ vì đơn giản hơn và không thêm tham số.

| Chỉ số (mean ± std, 3 seed) | cnn w8-flatten | cnn w8-flatten-aug2 |
|---|---|---|
| val_acc | 98,09 ± 0,16 | 97,89 ± 0,06 |
| val_shift4 | 60,55 ± 1,12 | 90,44 ± 1,20 |
| test_acc | 98,48 ± 0,10 | 98,42 ± 0,17 |
| shift2_acc | 95,30 ± 0,68 | 97,73 ± 0,10 |
| shift4_acc | 63,06 ± 1,25 | 91,39 ± 1,04 |

Độ chính xác thường gần như không đổi (test 98,48 so với 98,42, trong phạm vi nhiễu), trong khi độ bền khi dịch 4 px tăng khoảng 30 điểm.

Rủi ro triển khai: mô hình chỉ được huấn luyện và đánh giá trên MNIST với dịch ngang tối đa khoảng ±2-4 px. Với dữ liệu thật (xoay, đổi tỉ lệ, dịch dọc, nét viết hay độ dày khác phân phối MNIST) độ bền này không được đảm bảo, và xác suất đầu ra có thể quá tự tin (chưa kiểm tra hiệu chỉnh/calibration).

## Bonus diffusion

TinyUNet 349.633 tham số, `python diffuse.py --epochs 3` trên CPU (55.000 ảnh, train 848 s, loss 0,132 → 0,036). Sinh 64 ảnh bằng DDIM (eta=1):

| Lần gọi mạng | Giây cho 64 ảnh | ms/lần gọi | Chất lượng (`samples_*.png`) |
|---|---|---|---|
| 200 | 12,81 | 64,0 | nét dày, sạch; phần lớn đọc được là chữ số |
| 20 | 1,47 | 73,5 | gần như 200, thêm chút nhiễu lấm tấm |
| 5 | 0,44 | 88,2 | nét mờ, đứt đoạn; ít ảnh đọc rõ |

Thời gian sinh gần tỉ lệ thuận với số lần gọi mạng (200 → 5 lần gọi nhanh hơn ~29 lần); chi phí mỗi lần gọi tăng nhẹ khi ít bước do overhead cố định. 20 bước là điểm cân bằng tốt giữa chất lượng và tốc độ.
