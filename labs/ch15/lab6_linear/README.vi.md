# Lab 15.6 — Lớp tuyến tính nhanh (mốc M3)

Theo Mục 15.3 đến 15.8 (tr. 352–368) và Bài tập 1 đến 3 (tr. 370).

Viết `launchLinear(X, W, Y, batch, in, out)` để tính
`Y[batch x out] = X[batch x in] * W^T`. W lưu theo hàng với dạng (out, in), như
trọng số trong `nn.Linear` và ggml. Giao diện giống Lab 6.4, nên có thể dùng kernel
này thay cho M2. Bên trong là kernel Lab 15.5, điều chỉnh cho cách bố trí của dự án.
Theo ký hiệu trong sách, A = X (M = batch, K = in), B = Wᵀ (N = out) và C = Y.

## Phần bạn sẽ viết

Bắt đầu từ kernel Lab 15.5. Giữ nguyên `clear`, `loadTile` (giờ dùng cho ô X),
`mm` và `writeTile`. Có ba thay đổi.

1. **Ô W.** B = Wᵀ được lưu theo cột vì các hàng W là các cột B. Viết `loadTileT`
   để đọc ô W theo cách W được lưu, gồm 128 hàng, mỗi hàng 8 số float dọc theo k.
   Mỗi luồng đọc một float4 khi `in % 4 == 0`, còn lại đọc từng phần tử và điền
   số 0 ngoài biên. Chuyển vị khi ghi vào `B_s[k][n]`. Sau đó `mm` đọc dải B
   như một hàng liên tục của `B_s`, giống trong sách và Lab 15.5.
2. **Bước hàng của `B_s`, tức `LDB_S`.** Mã khởi đầu dùng `bN`. Kết quả đúng,
   nhưng cách ghi gây xung đột bank. Chọn bước hàng theo phân tích bên dưới.
3. **Tên.** Kernel là `fastLinearKernel<WARP>`. Tham số độ rộng warp mà Lab 15.5
   gọi là W được đặt tên WARP vì W ở đây là ma trận trọng số. Kernel Metal là
   `linear_m3`.

Xử lý `in == 0` để phép trừ `numTiles - 1` ở Hình 15.14 không tràn vòng.
`launchLinearWidth`, `launchLinear` và `launch.mm` đã hoàn chỉnh.

## Phần mở rộng của khóa học

Sách nhân hai ma trận lưu theo hàng và giao phần viết mã nạp vectơ, ghi vectơ và ánh
xạ ở Mục 15.5 làm bài tập. Các điều chỉnh dưới đây giúp kernel Lab 15.5 dùng được cách
bố trí của dự án.

- **Chuyển vị khi lưu W.** Nếu bỏ bước chuyển vị, `mm` sẽ đọc dải B dọc theo cột
  của ô dùng chung, cách nhau một bước hàng. Đổi hướng trong bộ nhớ dùng chung
  giữ cho dải được đọc là một hàng liên tục. Đây là cách đổi hướng của Lab 6.4 với
  kích thước 128 × 8.
- **`LDB_S = bN + 4 = 132`.** Phép ghi chuyển vị đi dọc các cột của `B_s`.
  Với quy tắc 32 bank rộng 4 byte của NVIDIA (`notes/today/ch15-facts.md` A2),
  lane t của warp w trong cách nạp float4 ghi từ nhớ
  `(4(t % 2) + j) * pitch + 16w + t / 2`. Khi bước hàng là 132, lấy phần dư mod
  32 cho `16(t % 2) + t / 2 + 4j + 16w`, tức 32 bank khác nhau. Theo ánh xạ nạp
  từng phần tử ở Hình 15.5 (lane t ghi n = 32s + 4w + t / 8, k = t % 8), chỉ số
  bank là `4(t % 8) + t / 8 + 4w` mod 32, cũng cho 32 bank khác nhau. Với bước
  hàng 128, hai cách lần lượt xung đột 2 chiều và 8 chiều. Chế độ ô W ở Mục 15.6
  minh họa cả hai cách. Hàng vẫn căn theo 16 byte và dải B vẫn liên tục. Bước
  132 số float tương đương 128 số float cộng 16 byte đệm, như cách MLX đệm các
  ô của nó. Apple không công bố quy tắc bank (C2), nên hiệu quả trên Metal cần đo.
- **Độ rộng warp.** Như Lab 15.5, dùng 32 hoặc 64 với wavefront AMD rộng 64. Khi đó
  khối chia thành 2 × 2 ô cấp wavefront dạng 64 × 64, lane xếp 8 × 8 và mỗi góc
  phần tư 32 × 32 (ch15-facts B1). `launchLinear` đọc `warpSize` của thiết bị.
  Trên Metal, trình chạy biên dịch `SIMD_WIDTH` theo `threadExecutionWidth` của
  pipeline (C1).
- **Các nhánh float4.** Nạp cần `in % 4 == 0`, ghi cần `out % 4 == 0`, và con
  trỏ phải trỏ ngay đầu vùng cấp phát để căn theo 16 byte. Trên CUDA, `cudaMalloc`
  cấp vùng căn theo ít nhất 256 byte (ch06-facts A3). Trên HIP, tài liệu AMD chưa
  nêu căn chỉnh của `hipMalloc` (ch15-facts B8), nên các nhánh float4 chưa được xác
  nhận ở đó. Trên Metal, dùng bộ đệm khai báo `device float4*` theo cách trong
  tài liệu Metal (ch06-facts C3).
- **Lớp 4096 → 4096** là cấu hình bổ sung trong phép đo, tương ứng kích thước ẩn của
  nhóm mô hình cỡ 7 tỷ tham số.

Như Lab 15.5, mã dùng khối một chiều 256 luồng (ghi chú “Unclear” 7). Mọi phép tính
chỉ số ô A có đệm dùng `bK + 1`, gồm cả độ lệch hàng (ghi chú “Unclear” 4). Bản
triển khai của Hình 15.14 chọn bộ đệm theo tính chẵn lẻ (ghi chú “Unclear” 8).

## Tệp cần dùng

- `work/kernel.cu` (CUDA, HIP và bộ giả lập) chứa các hàm hỗ trợ và
  `fastLinearKernel<WARP>`.
- `work/kernel.metal` chứa `linear_m3`. `work/launch.mm` đã có `encodeLinear`,
  gắn Y, X và W lần thứ hai dưới dạng float4 tại chỉ số 4, 5 và 6.
- `provided/` có sẵn `vendor_linear.cu` (cuBLAS, hipBLAS), `vendor_linear_mps.mm`
  (MPS), `occupancy.cu` (số thanh ghi và số khối mỗi SM trên CUDA, HIP) và
  `baselines.cmake`. Tệp cấu hình chép lời giải Lab 6.4 vào thư mục dựng và đổi
  tên hàm (`launchLinearM2`, `encodeLinearM2`) để làm mốc m2. Giữ nguyên các tệp này.

## Lệnh chạy

- Kiểm thử: chạy `python3 labs/pmpp.py run 15.6 --backend emu`, sau đó
  `--backend race`, rồi `python3 labs/pmpp.py run 15.6` trên GPU.
- Đo hiệu năng: `python3 labs/pmpp.py run 15.6 --bench`.

## Kiểm thử những gì?

- Các kích thước (batch, in, out) gồm (1,1,1), (1,40,260), (3,3,3), (128,8,128),
  (128,24,128), (130,9,131), (5,1,9), (17,33,9), (256,32,256), (3,0,5). GPU kiểm
  tra thêm (4,300,1000), (257,129,511), (1024,1024,1024), (8,4096,4096). Nền tảng
  `race` chạy (128,24,128), (130,9,131) và (1,40,260).
- Ca `(3,0,5)` có `in == 0`, nên Y phải toàn số 0. Ca này có giới hạn 30 giây.
  Nếu `numTiles - 1` tràn vòng vì `numTiles` không dấu và thiếu kiểm tra, bộ giả
  lập `emu` và Metal sẽ báo quá thời hạn thay vì chạy nhiều giờ.
- Mỗi kích thước chạy với độ rộng warp 32 và 64 trên mọi nền tảng. Độ rộng chỉ
  đổi luồng phụ trách từng đầu ra, nên cả hai phải cho cùng Y. Một ca bổ sung gọi
  `launchLinear` theo cách dùng của dự án (trên Metal là pipeline theo độ rộng
  mà thiết bị báo).
- X và W chứa đúng số phần tử cần thiết. Trên `emu`, đọc vượt hai mảng sẽ làm
  AddressSanitizer báo lỗi kèm dòng mã. Y bắt đầu bằng NaN. Sau Y là dải bảo vệ
  mà mọi phần tử phải giữ nguyên giá trị đánh dấu sau khi chạy.
- Kết quả được đối chiếu với `y = x W^T` tính bằng double trên CPU. Dung sai tỉ lệ
  với tổng |x w| của từng đầu ra. Mỗi ca trên GPU chạy hai lượt, điền lại NaN vào
  Y giữa hai lượt.
- Trên GPU, lời gọi thư viện được kiểm tra với cùng kết quả tham chiếu. Nếu lời
  gọi có sẵn này sai, lỗi nằm ở mã của khóa học.
- Hàm CPU tham chiếu `cpuLinear` nằm trong `main.cpp` của lab, theo quy ước dự án.
  `../shared/linear_test.hpp` khai báo hàm và chứa bài toán kiểm thử.

## Dự đoán trước khi đo

Phép đo chạy ba kernel trên lớp 1024 → 4096 của Lab 5.3 và 6.4 với batch 1, 4, 16,
64, 256 và 1024, cùng lớp 4096 → 4096 với batch 1, 16 và 256. Ba kernel là **m2**
(Lab 6.4, T = 16), **m3** (kernel của bạn) và **vendor** (cuBLAS, hipBLAS hoặc
`MPSMatrixMultiplication`). Các kernel lần lượt chạy trong mỗi vòng đo và phép
đo lấy vòng nhanh nhất.

Hãy ghi hai dự đoán.

1. Với batch 256 trên lớp 1024 → 4096, kernel M3 của bạn đạt bao nhiêu phần trăm
   tốc độ của thư viện?
2. Với batch 1, thứ tự nhanh đến chậm của m2, m3 và vendor là gì?

Cân nhắc những yếu tố sau.

- Khi batch bằng 1, cả ba phải đọc toàn bộ trọng số một lần. Cường độ ở Mục 15.2,
  0.5 m n / (m + n), luôn dưới 0.5 FLOP/B với m = 1. Ô cấp khối cao 128 hàng vẫn
  tính đủ 128 hàng, trong đó 127 hàng là phần đệm. Lớp 1024 → 4096 ở batch 1 khởi
  chạy bao nhiêu khối và các khối đó sử dụng được bao nhiêu phần GPU?
- Thư viện có thể chọn kernel theo kích thước. llama.cpp chuyển sang nhân ma
  trận với vectơ khi batch tối đa 8 (`MMVQ_MAX_BATCH_SIZE`, `MMVF_MAX_BATCH_SIZE`,
  ch15-facts D1). Chú thích của PyTorch cho biết gemv bị giới hạn bởi băng thông (D4).
- Thư viện dùng thêm các kỹ thuật được giới thiệu ở Mục 15.9. Cả ba mặc định tính
  FP32 (A10, B6, C6), nên chênh lệch đến từ kỹ thuật tối ưu.
- Apple không công bố quy tắc bank và số thanh ghi cho Metal (C2, C3). Apple
  khuyên tránh để nhiều luồng đọc cùng địa chỉ nhóm luồng, trong khi bố cục Mục
  15.5 chủ động làm việc đó (C2). GEMM của MLX dùng ô nhỏ hơn và 64 đến 128 luồng
  mỗi nhóm (D3). Tài liệu không cho biết vì sao tác giả chọn những thông số này.
- Mỗi vòng đo dùng lại X và W, nên bộ nhớ đệm đủ lớn có thể phục vụ các lượt đọc W.

Phép đo in thêm một hàng về kernel đã biên dịch. Với CUDA và HIP, trình thực thi
báo số thanh ghi mỗi luồng và số khối mỗi SM, cho phép kiểm tra lập luận ở Mục
15.7. Với Metal, báo `threadExecutionWidth`, giới hạn luồng và bộ nhớ nhóm luồng
của pipeline. Chương trình cũng in chế độ tính của thư viện. Các số liệu lấy từ
máy bạn chạy phép đo.

## Ghi chú về thư viện nhà cung cấp

- cuBLAS và hipBLAS đọc theo cột. Lời gọi là `cublasSgemm(h, CUBLAS_OP_T,
  CUBLAS_OP_N, out, batch, in, &1, W, in, X, in, &0, Y, out)`. Khi đọc theo cột, nó
  tính Yᵀ = W Xᵀ (phép suy ra của bài học trong `provided/vendor_linear.cu`).
  hipBLAS dùng cùng đối số. MPS đọc theo hàng và chỉ cần `transposeRight: YES`.
- Chế độ tính của handle được giữ mặc định. Trên NVIDIA, `NVIDIA_TF32_OVERRIDE=0`
  tắt TF32. Trên compute capability 10.0 và 10.3, có thể bật giả lập BF16x9 bằng
  `CUBLAS_EMULATE_SINGLE_PRECISION` mà không sửa mã. Khi bật, thư viện dùng thuật
  toán khác (A10). Chương trình đo in cả hai biến.
- `provided/vendor_linear.cu` và `provided/occupancy.cu` chưa được biên dịch cho
  CUDA hoặc HIP để xác nhận. Nếu một tệp không biên dịch được, cấu hình
  `-DPMPP_CH15_VENDOR_BLAS=OFF` hoặc `-DPMPP_CH15_OCCUPANCY_API=OFF` để chạy lab
  bỏ các hàng tương ứng. Khi thiếu lời giải Lab 6.4, kết quả sẽ thiếu các hàng m2.
