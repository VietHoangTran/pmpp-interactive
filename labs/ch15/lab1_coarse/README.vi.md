# Lab 15.1 — Kernel ô 128 × 128 gộp việc theo luồng

Theo Mục 15.3 (tr. 352–357), Hình 15.3 đến 15.7. Bước 1 trong 5 bước xây dựng mốc M3.

Viết phép nhân ma trận chia ô lớn trong sách, `C[M x N] = A[M x K] * B[K x N]`, với
ma trận lưu theo hàng và kích thước bất kỳ. Một khối 256 luồng tính một ô C kích thước
128 × 128. Mỗi luồng phụ trách một vùng 8 × 8 và giữ kết quả trong thanh ghi. Dọc theo
chiều trong, mỗi bước nạp 8 cột của A và 8 hàng của B vào bộ nhớ dùng chung. Kernel
`gemmCoarseKernel` dùng bốn hàm hỗ trợ (`clear`, `loadTile`, `mm`, `writeTile`) và
được khởi chạy qua `launchGemmCoarse`.

Tệp lời giải giải thích các điều chỉnh sau so với sách.

- Khối một chiều, gồm 256 luồng. Phần văn bản nói 16 × 16, còn Hình 15.3 chỉ đọc
  `threadIdx.x`.
- Khai báo `A_s` và `B_s` một lần ở đầu kernel.
- Dùng `int` cho kích thước và giữ thứ tự đối số `(A, B, C, M, K, N)` của Lab 5.3
  (số hàng của A, chiều trong, số cột của B) để dùng lại các lời gọi ở mốc M2.
- Các hàm hỗ trợ có `static`. Những bước sau liên kết lời giải của lab này vào chương
  trình đo. Trình liên kết của bộ giả lập CPU có thể âm thầm gộp hai hàm nội tuyến cùng
  tên nếu chúng thiếu khai báo tĩnh.
- Thuộc tính `__launch_bounds__(256)` báo cho trình biên dịch giới hạn kích thước khối.
  Khi thiếu thuộc tính này, HIP biên dịch cho khối lớn nhất mà thiết bị chấp nhận và
  có thể giảm số thanh ghi mỗi luồng (`notes/today/ch15-facts.md` B3).

## Tệp cần dùng

- Sửa `work/kernel.cu`, `work/kernel.metal` và `work/launch.mm`.
- `../shared/` chứa kiểm thử và chương trình đo dùng chung cho Lab 15.1 đến 15.5
  (`stage_driver.hpp`), các lời gọi GEMM của nhà cung cấp và bước chép lời giải Lab 5.3
  vào chương trình đo. Giữ nguyên thư mục này.

## Lệnh chạy

    python3 labs/pmpp.py run 15.1 --backend emu   # start here
    python3 labs/pmpp.py run 15.1                 # every backend you have
    python3 labs/pmpp.py run 15.1 --bench         # real devices only

Bắt đầu với bộ giả lập, sau đó chạy trên các nền tảng hiện có. Chỉ dùng lệnh cuối trên
thiết bị thực. Trên bộ giả lập, thiếu điểm đồng bộ cho kết quả sai ở mọi thứ tự chạy
luồng. AddressSanitizer dừng ở lượt đọc vượt biên đầu tiên của A hoặc B và báo dòng mã.

## Kiểm thử những gì?

- Mỗi cấu hình thử một trường hợp dễ sai: một phần tử, một khối với một cặp ô, ba cặp ô,
  ô bị cắt theo mọi chiều với K và N không chia hết cho 4, một hàng giải mã qua ba cột
  khối, K = 1, bốn khối đầy, N nhỏ và K = 0 (tổng rỗng, C phải toàn số 0). GPU kiểm
  tra thêm ma trận vuông cạnh 1024 và ba kích thước lớn có ô biên. Ca K = 0 có giới hạn
  30 giây. Nếu kernel vẫn chạy sau đó, lỗi có thể là điều kiện vòng lặp xử lý ô bị tràn
  vòng, hiện tượng được phân tích trong Lab 15.5.
- Trước mỗi lượt chạy, C được điền NaN. Sau C là 128 hàng bảo vệ chứa giá trị đánh dấu.
  Phần tử chưa được kernel ghi vẫn là NaN, còn thao tác ghi vượt hàng cuối sẽ làm đổi
  giá trị ở vùng bảo vệ. Thông báo lỗi cho biết trường hợp nào xảy ra.
- Kết quả được đối chiếu với bản tham chiếu trên CPU, với dung sai theo độ lớn của các
  tích được cộng. Metal không bảo đảm tính toán nghiêm ngặt theo IEEE.
- Với Metal, pipeline phải chấp nhận 256 luồng mỗi nhóm luồng. Metal có thể đặt giới hạn
  thấp hơn kernel yêu cầu, nên trình chạy kiểm tra trước khi gọi kernel.

## Trước khi đo hiệu năng

Hãy ghi hai dự đoán.

1. **Nhanh hơn kernel Lab 5.3 bao nhiêu lần ở kích thước 2048 × 2048 × 2048?** Cân nhắc
   ba yếu tố. Mô hình cho ô 16 × 16 của Lab 5.3 đạt 4 FLOP/B, còn ô 128 × 128 đạt
   32 FLOP/B, nghĩa là số byte yêu cầu từ bộ nhớ toàn cục giảm tám lần. Vòng lặp trong
   ở Hình 15.6 vẫn đọc hai giá trị từ bộ nhớ dùng chung cho mỗi phép nhân–cộng, giống
   Lab 5.3. Trên máy dùng để thử nghiệm khóa học, bộ nhớ đệm đã phục vụ phần lớn lượt
   đọc của Lab 5.3, nên mức tăng tốc do chia ô thấp hơn nhiều so với mô hình.
2. **Với lớp 1024 → 4096 ở batch 1, nhanh hay chậm hơn Lab 5.3?** Đếm số khối của từng
   kernel. Chương trình đo in 256 khối cho Lab 5.3 và 32 cho lab này. So sánh với số SM
   trên thiết bị lấy từ `python3 labs/pmpp.py doctor`. CUDA và HIP báo
   `multiProcessorCount`. Metal không báo số SM.

`--bench` lần lượt đo lời giải Lab 5.3 (T = 16), kernel của bạn và GEMM thư viện
(cuBLAS, hipBLAS hoặc MPS), lấy thời gian tốt nhất trong 5 lượt cho mỗi kernel. Các
kích thước gồm ma trận vuông cạnh 1024, 2048, 4096, lớp 1024 → 4096 với batch 1, 16,
256, 1024 và trường hợp K ngắn 4096 × 128 × 4096. Mỗi kernel được kiểm tra với kết quả
tham chiếu CPU trước khi đo. Chương trình cũng in thông tin thiết bị cho kernel. CUDA
và HIP báo số khối mỗi SM qua API độ chiếm dụng (sách ước lượng một khối ở tr. 363).
Metal báo giới hạn luồng của pipeline, độ rộng nhóm SIMD và bộ nhớ nhóm luồng. Đây là
kết quả đo và báo cáo trên máy của bạn.

## Ngoài nội dung sách

Các ghi chú sau dựa trên `notes/today/ch15-facts.md`.

- Metal dùng `METAL_FUNC`, macro trong tệp tiêu đề Apple cung cấp để luôn nội tuyến
  hàm. Đặc tả MSL không có thuộc tính nội tuyến. Vòng lặp được trải phẳng bằng
  `#pragma clang loop unroll(full)`, được trình biên dịch Apple chấp nhận và thư viện
  MLX sử dụng. Apple không công bố cú pháp điều khiển trải phẳng (C4).
  `[[max_total_threads_per_threadgroup(256)]]` tương ứng với `__launch_bounds__` (C3).
- Mốc so sánh dùng cuBLAS như trong sách (tr. 368), bổ sung hipBLAS và Metal
  Performance Shaders (B6, C6). cuBLAS và hipBLAS đọc theo cột, nên tích lưu theo hàng
  được tính qua `C^T = B^T A^T` (A10). Cả ba dùng FP32 mặc định và chương trình đo in
  chế độ tính. Các lời gọi cuBLAS và hipBLAS chưa được biên dịch trên máy CUDA hoặc
  ROCm. Nếu không biên dịch được, cấu hình `-DPMPP_CH15_VENDOR=OFF` (và
  `-DPMPP_CH15_OCCUPANCY_API=OFF` cho truy vấn độ chiếm dụng), như cách Lab 4.4 làm
  với truy vấn của nó.
