# Lab 3.4 · Một luồng mỗi phần tử, mỗi hàng hoặc mỗi cột

Đọc bài tập 1a và 1b (trang 64), dựa trên kernel ở Hình 3.11 (trang 61).

Hình 3.11 giao mỗi phần tử P cho một luồng. Bài tập yêu cầu hai cách chia việc khác.
Một cách giao cả hàng đầu ra cho một luồng, cách kia giao cả cột. Dùng ma trận vuông
`Width x Width` như trong bài tập.

Kernel mỗi phần tử và mã khởi chạy của nó đã có sẵn trong tệp. **Phần bạn viết**
gồm `rowKernel` với `launchRow`, và `colKernel` với `launchCol`. Mỗi kernel dùng
lưới 1D với khối 256 luồng và điều kiện biên.

- Sửa `work/kernel.cu` (CUDA, HIP hoặc trình giả lập).
- Sửa `work/kernel.metal` (`row_matmul`, `col_matmul`) và `work/launch.mm`
  (`encodeRow`, `encodeCol`). Hai kernel nhận một giá trị vô hướng
  `[[thread_position_in_grid]]` và dùng lưới 1D.
- Kiểm thử bằng `python3 labs/pmpp.py run 3.4`. Bắt đầu với `--backend emu`.
  AddressSanitizer dừng ở lượt truy cập đầu tiên ngoài buffer và báo dòng mã.
  `--backend race` chạy các luồng giả lập đồng thời và báo khi hai luồng ghi
  cùng một phần tử.
- Đo hiệu năng bằng `python3 labs/pmpp.py run 3.4 --bench`.

Mỗi kernel được kiểm thử và báo cáo riêng. Mã ban đầu qua kiểm thử ở kernel
viết sẵn, còn hai kernel bạn cần viết thì chưa. Một số chiều rộng khiến phần lớn
luồng trong khối 256 luồng không có việc.

Phép đo chạy cả ba kernel ở cùng một chiều rộng. Chương trình điều khiển tăng
gấp đôi chiều rộng cho đến khi kernel theo phần tử chạy đủ lâu để đo. Nó dừng
sớm nếu tăng thêm một lần sẽ khiến kernel chậm nhất mất quá nửa giây mỗi lượt.
Chương trình in chiều rộng đã chọn và lý do.

Trước khi đo, hãy xếp ba kernel từ nhanh nhất đến chậm nhất. Dự đoán thời gian
của cách một luồng mỗi hàng gấp bao nhiêu lần cách một luồng mỗi phần tử ở chiều
rộng dùng để đo. Cả ba thực hiện cùng số phép tính. Các cách khác nhau ở số
luồng chia sẻ công việc và hướng ghi của từng luồng.

Bài tập 1c yêu cầu nêu ưu nhược điểm của từng cách. Viết câu trả lời sau khi có
số đo.
