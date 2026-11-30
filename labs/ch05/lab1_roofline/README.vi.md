# Lab 5.1 · Mức trần của thiết bị là bao nhiêu?

Tham khảo sách §5.1 (trang 93–97) và kernel trong Hình 3.11 (trang 61).

Bài cung cấp hai kernel thăm dò. Phép cộng vectơ bị giới hạn bởi băng thông bộ nhớ.
Chuỗi phép nhân–cộng dùng thanh ghi bị giới hạn bởi tốc độ tính toán. Từ hai số đo,
hãy tính ngưỡng cường độ tính toán của thiết bị theo FLOP/B.

**Phần bạn làm** là viết kernel nhân ma trận cơ bản, mỗi luồng phụ trách một phần tử
đầu ra, và cấu hình khởi chạy cho mọi độ rộng ma trận.

- Sửa `work/kernel.cu` nếu dùng CUDA, HIP hoặc trình giả lập. Với Metal, sửa
  `work/kernel.metal` và `work/launch.mm`.
- Kiểm thử bằng `python3 labs/pmpp.py run 5.1`.
- Đo hiệu năng bằng `python3 labs/pmpp.py run 5.1 --bench`.

Trước khi đo, hãy dự đoán kết quả. Mô hình cho rằng kernel có cường độ 0,25 FLOP/B
đạt tối đa một phần tư giá trị băng thông, khi đổi từ GB/s sang GFLOP/s theo tỷ lệ đó.
Kernel của bạn sẽ nằm dưới, bằng hay trên mức trần này? Sau khi đo, giải thích kết quả.
Mục 5.1 của bài học phân tích vì sao số đo có thể vượt mức trần mô hình.

Các số liệu là kết quả đo hai kernel đơn giản trên máy bạn. Thông số đỉnh do nhà
cung cấp công bố có thể khác.
