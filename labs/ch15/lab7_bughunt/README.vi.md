# Lab 15.7 — Tìm lỗi trong lớp tuyến tính nhanh

Theo Mục 15.6 và 15.8 (tr. 361–368), Hình 15.12 và Bài tập 2 (tr. 370).

`work/kernel.cu` và `work/kernel.metal` chứa lớp tuyến tính nhanh của Lab 15.6 theo
bố cục dự án: `Y[batch x out] = X[batch x in] * W^T`, với W dạng (out, in) lưu
theo hàng. Cả hai tệp có **ba lỗi độc lập giống nhau**. Mã vẫn biên dịch được và một
số kích thước qua kiểm thử. Hãy tìm và sửa cả ba lỗi. `work/launch.mm` đã đúng.

Trước khi chạy, hãy đọc kernel và ghi lại nền tảng mà bạn dự đoán sẽ phát hiện mỗi
lỗi: `emu`, `race`, Metal, CUDA hay HIP. Sau khi chạy, đối chiếu với dự đoán
để xem GPU của bạn có che mất lỗi nào.

Cách làm theo Lab 5.4.

1. Bắt đầu với `python3 labs/pmpp.py run 15.7 --backend emu`. Bộ giả lập dùng thứ tự
   luồng xác định, nên lỗi đồng bộ lộ ra nhất quán. AddressSanitizer dừng ở lần truy
   cập vượt vùng cấp phát đầu tiên và báo dòng mã.
2. Sửa từng lỗi rồi chạy lại. Theo dõi cách kết quả kiểm thử thay đổi.
3. `python3 labs/pmpp.py run 15.7 --backend race` chạy các luồng đồng thời dưới
   ThreadSanitizer. Công cụ báo hai dòng mã có truy cập tranh chấp, giúp tìm chỗ thiếu
   điểm đồng bộ. Kết quả chỉ phản ánh các tranh chấp xảy ra trong lượt chạy đó.
4. Tiếp theo, chạy `python3 labs/pmpp.py run 15.7` trên GPU và ghi lại lỗi nào
   xuất hiện, lỗi nào bị che đi.

Các phép kiểm thử giống Lab 15.6. Chạy cùng các kích thước ở độ rộng warp 32 và 64.
Y được điền NaN trước, X và W chỉ cấp phát đúng số phần tử. Sau Y có dải bảo vệ mà
kernel phải giữ nguyên. Kết quả được so với bản tham chiếu CPU theo dung sai. Khi một
ca sai, hãy đọc hàng nào sai, kích thước nào qua hoặc thất bại, và dải bảo vệ có thay
đổi không. Trên GPU, mỗi ca chạy 10 lần, đưa Y về NaN trước từng lượt. Thông báo cho
biết số lượt cho kết quả sai.

Lab này chỉ kiểm thử tính đúng.
