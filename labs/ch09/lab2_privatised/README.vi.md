# Lab 9.2 — Histogram riêng trong bộ nhớ chia sẻ, giao thêm việc và gộp dãy

Trong sách, xem mục 9.4 đến 9.6 (trang 211–219), Hình 9.10, 9.14 và 9.15.

Viết hai kernel histogram ảnh 256 ô đếm. Mỗi khối giữ một bản riêng trong
bộ nhớ chia sẻ:

- `histogramShared` (`histogram_shared` trên Metal), Hình 9.14. Dùng vòng lặp bước
  nhảy để đặt các ô riêng về 0, rồi chờ tại hàng rào. Mỗi luồng đếm `coarseFactor`
  pixel bằng chỉ số xen kẽ và cập nhật các ô riêng bằng phép nguyên tử phạm vi
  khối. Sau hàng rào thứ hai, cộng mỗi ô riêng khác 0 vào ô chung bằng phép
  nguyên tử phạm vi thiết bị.
- `histogramRuns` (`histogram_runs` trên Metal), Hình 9.15. Dùng cùng cấu trúc và
  thêm bộ đếm dãy riêng mỗi luồng. Khi các pixel mà luồng xử lý liên tiếp có
  cùng giá trị, đếm chúng trong thanh ghi. Khi giá trị đổi, gộp cả dãy bằng một
  phép nguyên tử.

Hệ số giao thêm việc `coarseFactor` là đối số lúc chạy. Sách dùng macro lúc
biên dịch `COARSE_FACTOR`. Đối số cho phép đo nhiều hệ số với cùng bản dựng.

- Sửa hai kernel trong `work/kernel.cu` và hai kernel tương ứng trong
  `work/kernel.metal`. Các hàm gọi bên dưới kernel và `work/launch.mm` đã có
  sẵn. Cấu hình dùng 256 luồng mỗi khối (Metal giảm nếu pipeline hỗ trợ ít
  hơn) và `ceil(n / (coarseFactor * 256))` khối.
- Thư mục `provided/` chứa hai kernel đo đối chiếu. Giữ nguyên
  `refHistogramBasic` (Hình 9.6, một luồng mỗi pixel) và
  `refHistogramContiguous` (Hình 9.12, bản riêng trong bộ nhớ chia sẻ và chỉ số
  liên tiếp). Bộ kiểm thử cũng chạy hai kernel đó.
- Trên Metal, các hàm nguyên tử chỉ nhận kiểu nguyên tử. Các ô riêng là mảng
  `threadgroup atomic_uint` khai báo trong thân kernel. Đặt chúng về 0 bằng
  `atomic_store_explicit` và đọc ở bước gộp bằng `atomic_load_explicit`.
  `work/kernel.metal` có bảng tên tương ứng. Đặc tả MSL không minh họa cách
  khai báo mảng nguyên tử nhóm luồng này, nhưng mã đang được sử dụng trong
  thực tế có dạng đó (`notes/today/ch09-facts.md`, C1). Nếu trình biên dịch
  của bạn từ chối, dùng tham số
  `threadgroup atomic_uint* [[threadgroup(0)]]` và
  `setThreadgroupMemoryLength` như histogram MPS của PyTorch (tham số trong
  `HistogramKernel.metal`, kích thước đặt ở `HistogramKernel.mm`, D2).
- Kiểm thử bằng `python3 labs/pmpp.py run 9.2`. Bắt đầu với `--backend emu` rồi
  chạy `--backend race`.
- Đo trên GPU bằng `python3 labs/pmpp.py run 9.2 --bench`.

## Bộ kiểm thử làm gì?

Mỗi trường hợp so sánh chính xác cả 256 số đếm với vòng lặp tuần tự của Hình
9.2 trong `main.cpp`. Trình chạy đặt `bins` về 0 trước mỗi lần gọi.

- Chiều rộng × chiều cao ảnh gồm 1 × 1, 255 × 1, 256 × 1, 257 × 1, 64 × 64,
  100 × 100. Trên GPU có thêm 1024 × 1024 và 4096 × 1025. Hầu hết các ảnh để
  lại khối cuối có ít pixel hơn số luồng.
- Hệ số giao thêm việc gồm 1, 3, 4 và 16.
- Dùng bốn loại ảnh với seed cố định: byte ngẫu nhiên phân bố đều, ảnh đồng
  nhất (mọi pixel bằng 200), ảnh bầu trời (mỗi hàng một giá trị, thay đổi chậm
  giữa các hàng) và ảnh sọc (các dãy 8 byte giống nhau).
- Trên GPU, mỗi cấu hình được gọi 5 lần.

Khả năng phát hiện lỗi của từng backend:

- `emu` và `race` cấp bộ nhớ chia sẻ mới cho mỗi khối với byte `0xCD` ở mọi vị
  trí. Vì vậy thiếu vòng lặp đặt về 0 luôn cho kết quả sai ở đó. GPU có thể
  tình cờ cấp bộ nhớ chứa 0 khiến lần chạy này qua.
- Thiếu hàng rào làm sai kết quả ở ít nhất một trong ba thứ tự luồng của
  `emu`. `race` báo các dòng liên quan.
- `race` chạy từng khối 256 luồng riêng vì khối trên 128 luồng được chạy lần
  lượt. Chế độ này không thấy tranh chấp giữa hai khối trong bước gộp. Phép
  `+=` thường ở đó có thể làm mất lượt đếm trên GPU.
- Có hai lỗi vẫn qua mọi kiểm thử. Thứ nhất, vòng lặp xóa hoặc gộp giả sử một
  luồng mỗi ô (`b < blockDim.x` hoặc bỏ hẳn vòng lặp) vẫn cho kết quả đúng vì
  cấu hình ở đây dùng 256 luồng và 256 ô. Với kích thước khối khác, mã sẽ sai,
  nên hãy viết vòng lặp theo sách. Lab 9.1 thử kernel dùng vùng cấp phát ở
  64 và 128 luồng. Thứ hai, chỉ số liên tiếp (Hình 9.12) vẫn đếm đúng. Cách
  chia pixel cho từng luồng chỉ đổi tốc độ, và phép đo cho thấy chênh lệch.

## Trước khi đo

`--bench` đo trên 2^26 pixel (8192 × 8192 để ảnh bầu trời có hàng dài, hoặc ít
hàng hơn nếu thiết bị báo thiếu bộ nhớ). Ba đầu vào gồm byte phân bố đều, ảnh
đồng nhất và ảnh bầu trời. Các cấu hình gồm `basic` có sẵn, `contiguous` có
sẵn với hệ số 16, `shared` của bạn với hệ số 1, 4, 16, 64, và `runs` của bạn
với hệ số 16. Trình chạy in Gpixel/s cho lần tốt nhất trong 5 lượt và ba phép
so sánh dưới đây. Ghi dự đoán trước:

1. `shared` với hệ số 16 nhanh gấp bao nhiêu lần `basic` trên ảnh đồng nhất?
   Mục 9.4 cũng đặt câu hỏi này.
2. `shared` dùng chỉ số xen kẽ nhanh gấp bao nhiêu lần `contiguous` khi cùng
   hệ số 16 và byte phân bố đều? Mục 9.5 cũng hỏi. Sách lý giải bằng gộp truy
   cập: trong một bước, các luồng cùng warp nên đọc các byte kề nhau (trang
   216). NVIDIA mô tả giao dịch 32 byte mỗi warp (A7), AMD mô tả yêu cầu
   theo dòng cache (B3). Apple chưa công bố quy tắc gộp (C4), nên trên Mac
   hãy dựa vào số đo.
3. `runs` có nhanh hơn `shared` trên ảnh bầu trời và trên byte phân bố đều
   không? Trang thực hành lưu dự đoán này.

Đây là số đo trên thiết bị của bạn. Bước đặt `bins` về 0 trước mỗi lượt nằm
ngoài khoảng đo.
