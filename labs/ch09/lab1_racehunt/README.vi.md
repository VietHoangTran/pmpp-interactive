# Lab 9.1 — Tìm tranh chấp trong hai kernel histogram

Trong sách, xem mục 9.2 đến 9.4 (trang 203–213), Hình 9.6 và 9.9. Các lỗi trong lab
do khóa học đưa vào.

Hai tệp `work/kernel.cu` và `work/kernel.metal` chứa hai kernel histogram 256 ô đếm
cho ảnh 8 bit:

- `histogramBasic` (`histogram_basic` trên Metal), Hình 9.6. Mỗi pixel có một luồng cộng
  một vào ô đếm tương ứng.
- `histogramPool` (`histogram_pool` trên Metal), Hình 9.9. Mỗi khối dùng một histogram
  riêng trong vùng cấp phát ở bộ nhớ toàn cục. Khối cập nhật bản riêng bằng phép nguyên tử
  phạm vi khối, rồi gộp các ô có giá trị khác 0 vào histogram chung.

Hai kernel có tổng cộng **ba lỗi độc lập**. Mã vẫn biên dịch. Hãy tìm và sửa cả ba.

- Sửa hai kernel trong `work/kernel.cu` và `work/kernel.metal`. Cùng ba lỗi xuất hiện
  trong cả hai tệp. Hai hàm gọi `launchHistogramBasic` và `launchHistogramPool` cùng tệp
  `work/launch.mm` đã đúng.
- Bên gọi đặt `bins` và vùng cấp phát về 0. Vùng cấp phát chứa
  `ceil(width × height / threadsPerBlock) × 256` ô đếm, tức một histogram riêng mỗi khối.
- Kiểm thử với `python3 labs/pmpp.py run 9.1 --backend emu`, sau đó dùng `--backend race`
  rồi chạy `python3 labs/pmpp.py run 9.1` trên GPU.
- Đo trên GPU bằng `python3 labs/pmpp.py run 9.1 --bench`.

## Bộ kiểm thử làm gì?

Mỗi trường hợp so sánh đủ 256 số đếm với vòng lặp tuần tự của Hình 9.2 trong
`main.cpp`. Các số đếm là số nguyên nên phải khớp chính xác.

- Ảnh có chiều rộng × chiều cao 1 × 1, 63 × 1, 64 × 1, 100 × 10 và 64 × 64. Trên
  GPU có thêm 1024 × 1024 và 3000 × 1001.
- Bốn dạng ảnh, sinh từ seed cố định: byte ngẫu nhiên phân bố đều, ảnh đồng nhất
  (mọi pixel bằng 200), các dải dài giá trị 0 hoặc 255, và ảnh chuyển sắc mượt.
- Khối 64 hoặc 128 luồng đều có ít luồng hơn 256 ô đếm, nên vòng lặp gộp phải chạy
  theo bước nhảy. Trên GPU có thêm khối 256 luồng và khối lớn nhất kernel chấp nhận.
- Các trường hợp của kernel cơ bản chạy trước, rồi đến kernel dùng vùng cấp phát.
  Mỗi lỗi xuất hiện trong nhóm kiểm thử của kernel tương ứng. Trường hợp đầu của mỗi
  kernel là ảnh đồng nhất dùng 64 khối, mỗi khối 64 luồng. Mọi luồng cùng cập nhật
  một ô, mức tranh chấp cao nhất.
- Trên GPU, mỗi cấu hình được gọi 20 lần với các bộ đệm vừa đặt về 0. Nếu sai, báo
  cáo cho biết số lần có kết quả sai. Các chế độ giả lập gọi kernel một lần.

## Dự đoán trước khi chạy

Đọc `work/kernel.cu` và ghi lại những lỗi bạn nhận ra. Với mỗi lỗi, dự đoán backend
nào sẽ phát hiện và vì sao. Sau đó chạy `emu`, `race` và GPU rồi điền bảng:

| Lỗi | `emu` | `race` | GPU của bạn |
|---|---|---|---|
| 1 | | | |
| 2 | | | |
| 3 | | | |

## Cách thực hiện

1. Chạy trình giả lập trước với `python3 labs/pmpp.py run 9.1 --backend emu`.
   Chế độ này chạy một luồng tới khi gặp hàng rào hoặc kết thúc rồi mới chuyển
   luồng, theo ba thứ tự cố định. Thiếu hàng rào cho kết quả sai trong các ca
   kiểm thử của lab này. Thiếu phép nguyên tử sẽ không lộ ở đây vì luồng không
   bị ngắt giữa chừng khi chạy `++bins[b]`. Bạn sẽ thấy một trong ba lỗi.
2. Chạy `python3 labs/pmpp.py run 9.1 --backend race`. Chế độ này chạy đồng thời
   các luồng dưới ThreadSanitizer, vài khối mỗi lần và tối đa 128 luồng mỗi khối.
   Nếu hai luồng truy cập cùng vùng nhớ mà thiếu đồng bộ, báo cáo ghi cả hai lượt
   truy cập dù số đếm tình cờ đúng. Xem số dòng sau `kernel.cu:`. Một lượt trong
   cặp có thể nằm trong phép nguyên tử của trình giả lập
   (`pmpp_emu::atomic_rmw ... fetch_add`). Đó là lời gọi `atomic_ref` của bạn đang
   tranh chấp với lượt truy cập thường ở dòng kia. ThreadSanitizer báo mỗi cặp
   dòng một lần mỗi lượt chạy. Hãy đọc trường hợp đầu của mỗi kernel, vì trường
   hợp sau có thể qua dù lỗi vẫn còn.
3. Sửa một chỗ rồi chạy lại. Ghi nhận các lỗi còn lại thay đổi ra sao.
4. Chạy trên GPU với `python3 labs/pmpp.py run 9.1`. Ghi lỗi nào xuất hiện và lỗi
   nào chưa thấy.

Nếu cần phép nguyên tử, hãy dùng `cuda::atomic_ref<unsigned int, scope>` trên ô
đếm và gọi `fetch_add(..., cuda::memory_order_relaxed)` như sách. Chọn phạm vi
theo các luồng dùng chung ô: `cuda::thread_scope_block` nếu cùng khối,
`cuda::thread_scope_device` nếu khác khối. Bản riêng giữ phạm vi khối. Trên Metal,
hàm nguyên tử yêu cầu kiểu nguyên tử. Hãy đổi tham số thành `device atomic_uint*`
và dùng `atomic_fetch_add_explicit` (`notes/today/ch09-facts.md`, C1). Host vẫn
cấp phát các ô đếm 32 bit thông thường.

Hàng rào Metal dùng `threadgroup_barrier(mem_flags::...)` để xác định loại bộ nhớ
cần đồng bộ. Kernel dùng vùng cấp phát cần cờ nào và vì sao? Xem các cờ và tác
dụng của chúng trong `notes/today/ch05-facts.md`, C2.

## Đọc bảng kết quả

Đối chiếu kết quả trên GPU với điều mà tài liệu nhà cung cấp đảm bảo cho thiết
bị khác (`notes/today/ch09-facts.md`):

- Các phép nguyên tử trên một vị trí chạy lần lượt theo thứ tự không cố định.
  Khi nhiều luồng của một warp dùng lệnh ghi thường vào cùng vị trí, NVIDIA
  không xác định luồng nào ghi cuối (A3). AMD cũng không xác định thứ tự phép
  nguyên tử cùng địa chỉ (B1). Hai luồng chạy `++bins[b]` thông thường tạo tranh
  chấp dữ liệu có hành vi không xác định. Mất lượt đếm là một kết quả thường
  gặp (A2, A3).
- Đặc tả Metal nói đối tượng kiểu nguyên tử tránh được tranh chấp dữ liệu (C1).
  Đặc tả không nêu quy tắc tương tự cho truy cập thường.
- Các công cụ GPU được nêu ở đây không chỉ ra cặp dòng của tranh chấp này.
  `compute-sanitizer --tool racecheck` chỉ kiểm tra bộ nhớ chia sẻ nên bỏ sót
  các ô đếm toàn cục (A10). AMD chưa công bố công cụ dò tranh chấp (B6). Shader
  Validation của Metal không liệt kê kiểm tra này (C5). Backend `race` dùng
  ThreadSanitizer trên luồng CPU (E1), nên lần chạy sạch chỉ phản ánh những
  cách xen kẽ đã thực sự xảy ra.

Một cấu hình qua 20 lần trên GPU chỉ cho bạn 20 lịch chạy đã thử trên một thiết bị.

## Trước khi đo

`--bench` đo cả hai kernel trên 2^26 pixel (ít hơn nếu thiết bị báo bộ nhớ không
đủ chứa ảnh và vùng cấp phát), với 256 luồng mỗi khối, trên byte phân bố đều và
ảnh đồng nhất. Phép đo lấy thời gian tốt nhất trong 5 lượt. Hãy ghi trước:

1. Kernel cơ bản chạy lâu gấp bao nhiêu lần trên ảnh đồng nhất so với byte
   phân bố đều? Mục 9.3 đặt cùng câu hỏi rồi hiện lời giải.
2. Kernel dùng vùng cấp phát nhanh gấp bao nhiêu lần kernel cơ bản trên ảnh
   đồng nhất? Trang thực hành lưu dự đoán này.

Mô hình trong sách (mục 9.3, trang 209–210) cho tỉ số thứ nhất tối đa 256 lần.
Các phép nguyên tử cùng địa chỉ không thể xen kẽ, còn byte phân bố đều trải
chúng ra 256 địa chỉ. Hai yếu tố có thể làm số đo thấp hơn. GPU thực hiện phép
nguyên tử phạm vi thiết bị ở cache L2, rút ngắn mỗi lượt (NVIDIA, A4 và AMD,
B2, còn Apple chưa công bố, C4). Trình biên dịch có thể gộp nhiều phép nguyên
tử cùng địa chỉ của một warp thành một. NVIDIA nêu điều đó xảy ra “trong nhiều
trường hợp” ở bài viết cập nhật năm 2017 mà không ghi điều kiện (A9). Trình biên
dịch AMD chỉ gộp khi chứng minh được cả wavefront dùng cùng địa chỉ. Ô đếm lấy
từ giá trị pixel không đáp ứng điều kiện đó (B5).

Đây là số đo trên thiết bị của bạn. Bước đặt các ô đếm và vùng cấp phát về 0
trước mỗi lượt được thực hiện ngoài khoảng đo.

## Phạm vi khi gộp kết quả

Nếu dùng `cuda::thread_scope_block` ở bước gộp thay cho phạm vi thiết bị, các
kiểm thử trong lab vẫn có thể qua. Hai chế độ giả lập bỏ qua phạm vi
(`labs/README.md`) và Metal không có tham số này cho cập nhật nguyên tử. Theo
mô hình bộ nhớ CUDA, hai khối cập nhật cùng một ô đếm chung sẽ tranh chấp nếu
phạm vi của mỗi lượt không bao gồm luồng thực hiện lượt kia. Tranh chấp như
vậy dẫn đến hành vi không xác định (A2). Hãy chọn phạm vi của mọi luồng có thể
cập nhật ô đếm chung.
