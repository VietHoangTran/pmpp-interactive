# Lab 5.4 · Tìm lỗi tranh chấp dữ liệu

Tham khảo sách §5.4 và §5.5.

`work/kernel.cu` và `work/kernel.metal` chứa kernel nhân ma trận chia ô
có kiểm tra biên với **ba lỗi độc lập**. Mã vẫn biên dịch được. Hãy tìm và
sửa cả ba lỗi.

1. Chạy `python3 labs/pmpp.py run 5.4 --backend emu` trước. Trình giả lập dùng
   thứ tự luồng có thể lặp lại, nên lỗi đồng bộ sẽ tái hiện. AddressSanitizer
   dừng ở lượt truy cập ngoài vùng cấp phát đầu tiên và chỉ dòng mã.
2. Sửa một lỗi rồi chạy lại. Các lỗi còn thấy sẽ thay đổi theo từng lần sửa.
3. Để có thêm bằng chứng về lỗi đồng bộ, chạy
   `python3 labs/pmpp.py run 5.4 --backend race`. Trình giả lập cho các luồng
   chạy đồng thời dưới ThreadSanitizer. Báo cáo nêu hai dòng chứa thao tác đọc
   và ghi xung đột, giúp xác định chỗ thiếu hàng rào. Công cụ chỉ phát hiện
   xung đột xảy ra trong lần chạy đó, nên báo cáo sạch chưa đủ chứng minh
   kernel đúng.
4. Sau đó chạy trên GPU bằng `python3 labs/pmpp.py run 5.4`. Ghi lại lỗi nào
   xuất hiện trên GPU và lỗi nào chỉ thấy trên trình giả lập.

Lab này tập trung vào tính đúng đắn và không có phép đo hiệu năng.
