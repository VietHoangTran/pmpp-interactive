# Lab 19.1 — Tính một lớp tích chập theo hai cách

Đọc sách mục 19.2 (tr. 460–463, Hình 19.5 và 19.7) và mục 19.3 (tr. 463–472,
Công thức 19.4, Công thức 19.5, Hình 19.11).

Tính một lớp tích chập như trong sách (bước trượt 1, không đệm) theo hai cách. Đo
thời gian của cả hai rồi đối chiếu với GEMM ngầm định ở Hình 19.11.

- X có dạng N × C × H × W, F có dạng M × C × K × K và Y có dạng
  N × M × H_out × W_out (NCHW), tất cả dùng `float` theo thứ tự từng hàng.
  H_out = H − K + 1, W_out = W − K + 1 và P = H_out × W_out là số pixel
  của một bản đồ đầu ra.

## Phần bạn làm

**(1) Tích chập trực tiếp.** Viết `convDirectKernel` và
`launchConvDirect(X, F, Y, N, C, H, W, M, K)` theo bản sửa của Hình 19.7.
Mỗi pixel đầu ra có một luồng, mỗi khối có `TILE_WIDTH x TILE_WIDTH` luồng.
Dùng lưới `(M, T, N)` với chỉ số ô lát trải theo từng hàng như Hình 19.5
và phép chia làm tròn lên. Kiểm tra biên ở mọi đầu ra và tự đổi
`X[n, c, h + p, w + q]` trong sách thành chỉ số phẳng.

**(2) Mở cuộn + GEMM.** `unrollKernel` và `launchUnroll(X, n, Bt, C, H, W, K)`
ghi đầu vào sau mở cuộn của mẫu n dưới dạng chuyển vị Bt = B^T.
Có P hàng, mỗi hàng ứng với một pixel đầu ra và chứa C × K × K giá trị mảnh
của pixel đó theo thứ tự (c, p, q) của sách. Sau đó, trong
`launchConvGemm(X, F, Y, Bt, N, C, H, W, M, K)`, với mỗi mẫu hãy mở cuộn vào
vùng nhớ tạm `Bt` và gọi GEMM M2 của dự án từ Lab 6.4:

```
launchLinear(X, W, Y, batch, in, out)   // Y[batch x out] = X[batch x in] * W^T, W stored (out, in)
```

Chọn sáu đối số để Y của mẫu có dạng M × P (NCHW) và đọc F tại chỗ. Lời gọi này
là trọng tâm của lab vì nó cho thấy cách tái sử dụng giao diện GEMM của dự án.

**Metal.** Viết `conv_direct` và `unroll_input` trong `kernel.metal`, rồi
viết `encodeConvDirect`, `encodeUnroll` và `encodeConvGemm` trong `launch.mm`.
`encodeConvGemm` duyệt qua các mẫu trong một compute encoder và gọi
`encodeLinearAt` có sẵn. Hàm này gắn kernel `linear` của Lab 6.4 với độ lệch
byte trong từng bộ đệm. Compute encoder thông thường thực hiện các dispatch
theo thứ tự và theo dõi xung đột truy cập bộ đệm, nên có thể dùng lại cùng vùng
nhớ tạm cho mọi mẫu (`notes/today/ch02-facts.md` C9).

Driver cũng đo kernel có sẵn theo bản sửa của Hình 19.11 để đối chiếu với hai
cách bạn viết.

## Những điểm mã nguồn khác với sách

- Hình 19.5 chia `W_out / TILE_WIDTH`, làm bỏ sót 12 hàng và 12 cột của đầu ra
  28 × 28 trong LeNet C1. Làm tròn lên rồi cho các luồng không có pixel bỏ qua.
- Hình 19.7 lược bỏ kiểm tra biên và các tham số H, W, M mà phép đổi sang chỉ số
  phẳng cần. Sách cũng đặt tên biến `dim3` là `blockDim` và `gridDim`.
  Lab dùng `dimBlock` và `dimGrid` như Lab 6.4 để tránh che khuất các biến
  dựng sẵn cùng tên.
- Sách mô tả mở cuộn tường minh và chi phí của nó (tr. 467) rồi chuyển sang
  phiên bản ngầm định. Kernel mở cuộn tường minh ở đây do dự án viết.
- Bản sửa của Hình 19.11 nằm trong `provided/implicit_gemm.*`. Số pha được làm
  tròn lên. Biểu thức `(C*K*K) / TILE_WIDTH` trong sách chỉ chạy một pha khi
  C × K × K = 25, làm mất 9 trên 25 số hạng. Kiểm tra biên khi nạp F và gom X
  để điền 0 ngoài phạm vi, đồng thời bỏ qua lượt ghi ngoài phạm vi (bài tập
  sách để lại ở tr. 470). Mã máy chủ bổ sung khởi chạy
  `(ceil(P / 16), ceil(M / 16), N)` khối.

## Các tệp

- `work/kernel.cu` (CUDA, HIP, bộ mô phỏng): `convDirectKernel`,
  `launchConvDirect`, `unrollKernel`, `launchUnroll`, `launchConvGemm`.
- `work/kernel.metal`: `conv_direct`, `unroll_input`.
- `work/launch.mm`: `encodeConvDirect`, `encodeUnroll`, `encodeConvGemm`.
  Hàm cuối `convGemmScratchProblem` có sẵn. Trước khi driver cấp phát vùng nhớ
  tạm, hàm so kích thước B^T của một mẫu với `maxBufferLength` của thiết bị.
  Metal giới hạn một bộ đệm ở giá trị này, tối thiểu 256 MB theo tài liệu
  Apple (`notes/today/ch19-facts.md` C2). Nếu vượt giới hạn, driver báo lỗi
  và bỏ qua cấp phát.
- Các tệp cấp sẵn trong `provided/`:
  - `gemm.cmake` chọn kernel Lab 6.4 cho đường GEMM (xem bên dưới).
  - `linear_at.mm` chứa `encodeLinearAt`, phiên bản của `encodeLinear` từ
    Lab 6.4 có thêm độ lệch byte.
  - `implicit_gemm.cu`, `implicit_gemm.metal`, `implicit_gemm_launch.mm`
    chứa bản sửa Hình 19.11 với `launchConvImplicitGemm` và
    `encodeConvImplicitGemm`.
- `main.cpp` là driver. Hàm tham chiếu CPU `cpuConvLayer` dựa trên Hình 19.4,
  với chỉ số phẳng và tổng tích lũy ở độ chính xác double.

**Chọn GEMM.** Mặc định đường chạy gọi lời giải tham khảo của Lab 6.4. Để dùng
kernel bạn tự viết ở Lab 6.4, đặt `PMPP_CH19_GEMM=work`. Đặt `PMPP_CH19_GEMM=m2`
hoặc bỏ biến môi trường để quay lại lời giải tham khảo. Lựa chọn được đọc khi
cấu hình lab, bước mà `pmpp.py` thực hiện trước mỗi lượt chạy. Bài kiểm tra và
phép đo in phiên bản đã chạy, “m2 reference” hoặc “m2 yours”.

## Lệnh

- Kiểm tra bằng `python3 labs/pmpp.py run 19.1 --backend emu` trước. Chế độ này
  chạy dưới AddressSanitizer. Nếu có lượt đọc hoặc ghi ngoài X, F, Bt hoặc Y,
  nó dừng và hiển thị dòng mã. Sau đó dùng `--backend race` rồi chạy
  `python3 labs/pmpp.py run 19.1` trên GPU.
- Đo bằng `python3 labs/pmpp.py run 19.1 --bench`.
- Đo với M2 bạn tự viết bằng
  `PMPP_CH19_GEMM=work python3 labs/pmpp.py run 19.1 --bench`.

## Các bài kiểm tra kiểm tra gì

Cấu hình (N, C, H, W, M, K) trên mọi backend:

- Ví dụ trong sách, (1, 3, 3, 3, 2, 2), với số nguyên từ Hình 19.2.
  Y phải bằng đúng `14 20 15 24 / 12 24 17 26`. Float biểu diễn chính xác
  các số nguyên nhỏ này nên phép so sánh dùng dung sai 0.
- Cùng ví dụ với hai mẫu, (2, 3, 3, 3, 2, 2).
- LeNet C1, (2, 1, 32, 32, 6, 5). C × K × K = 25, đầu ra 28 × 28 và M = 6,
  đều không chia hết cho 16. Bản in của Hình 19.5 và 19.11 xử lý sai các
  kích thước này.
- LeNet C3, (2, 6, 14, 14, 16, 5). C × K × K = 150 và đầu ra 10 × 10.
- Tích chập theo từng pixel, (2, 8, 7, 9, 5, 1). Đầu ra một pixel,
  (1, 4, 5, 5, 3, 5), nên P = 1. Bản đồ chữ nhật, (1, 2, 9, 17, 3, 3).
  C × K × K là bội số của 16, (1, 16, 6, 6, 16, 2).
- Trên GPU còn có (4, 64, 56, 56, 64, 3), (8, 256, 14, 14, 256, 3) và
  (2, 3, 224, 224, 64, 3).
- `race` chạy ví dụ trong sách, (1, 2, 9, 17, 3, 3) và (1, 6, 14, 14, 16, 5).
  GEMM và kernel ngầm định dùng chung ô lát qua các hàng rào.

Bốn kiểm tra trên mỗi cấu hình:

- **(a) Chỉ mở cuộn.** So sánh chính xác từng phần tử B^T của mọi mẫu với bản
  mở cuộn CPU. Lỗi chỉ số hiện rõ là lỗi mở cuộn, kèm hàng, cột và phần tử X
  cần đọc.
- **(b) Đường trực tiếp** và **(c) đường mở cuộn + GEMM** đối chiếu với
  `cpuConvLayer`. Dung sai tỉ lệ với tổng |x f| của mỗi đầu ra. Nếu (a) đúng
  mà (c) sai, thông báo chỉ đến các đối số của lời gọi GEMM.
- **(d) GEMM ngầm định cấp sẵn.** Nếu sai ở đây, thông báo quy lỗi cho mã của khóa học.

X và F chứa đúng số phần tử float. Trong bộ mô phỏng, Bt cũng chứa đúng
P × C × K × K phần tử. Y bắt đầu bằng NaN và có dải giá trị đánh dấu ở cuối
phải còn nguyên sau khi chạy. Trên GPU, Bt cũng có dải đánh dấu. Mỗi kiểm
tra trên GPU chạy hai lần, với Y và Bt được đặt lại về NaN giữa hai lần.

Mã khởi đầu biên dịch được. Các kernel rỗng để Bt và Y giữ NaN nên kết quả
kiểm tra báo sai.

## Dự đoán trước khi đo

Chỉ đo trên thiết bị thật (`emu` báo bỏ qua). Năm cấu hình (N, C, H, W, M, K):

| Lớp | Cấu hình | GEMM mỗi mẫu, M × C·K·K × P | Tỉ lệ mở rộng, CT 19.4 |
|---|---|---|---|
| Đầu (early) | (8, 3, 224, 224, 64, 3) | 64 × 27 × 49284 | 8,84 |
| Giữa (middle) | (8, 64, 56, 56, 64, 3) | 64 × 576 × 2916 | 8,37 |
| Cuối (late) | (8, 256, 14, 14, 256, 3) | 256 × 2304 × 144 | 6,61 |
| Theo từng pixel (pointwise) | (8, 256, 14, 14, 256, 1) | 256 × 256 × 196 | 1 |
| Nhỏ (small) | (64, 6, 14, 14, 16, 5), LeNet C3 với lô 64 mẫu | 16 × 150 × 100 | 12,76 |

Tỉ lệ mở rộng được tính theo Công thức 19.4, K² H_out W_out / (H W). Với mỗi
lớp, ba đường chạy luân phiên và lấy thời gian tốt nhất qua nhiều vòng:
kernel trực tiếp của bạn, mở cuộn + GEMM của bạn và GEMM ngầm định cấp sẵn.
Với mở cuộn + GEMM, đo cả lớp, sau đó đo riêng N lượt mở cuộn rồi N lượt
GEMM trên vùng nhớ tạm đã điền.

Ghi trước ba con số:

1. Ở lớp cuối, mở cuộn + GEMM nhanh hơn hoặc chậm hơn bao nhiêu lần so với trực tiếp.
2. Cùng tỉ số ở lớp đầu.
3. Ở lớp đầu, mở cuộn chiếm bao nhiêu phần thời gian của đường mở cuộn + GEMM.

Các yếu tố cần cân nhắc:

- Kernel trực tiếp yêu cầu 0,25 FLOP/B. Mỗi đầu ra tính C × K × K phép nhân–cộng,
  mỗi phép cần hai lượt nạp (xem ghi chú mục 19.2). Các luồng lân cận đọc các
  mảnh chồng lấn nên bộ nhớ đệm có thể phục vụ nhiều lượt nạp. Hãy so kết quả
  kernel cơ bản của bạn ở Lab 5.1 với trần 0,25 FLOP/B trên roofline mục 5.1.
- Mở cuộn ghi B^T và GEMM đọc lại. Kích thước B^T bằng kích thước X của một mẫu
  nhân tỉ lệ mở rộng.
- Với ô lát 16 × 16, lớp cuối có 16 hàng ô lát, 9 cột ô lát và 144 pha.
  Lớp đầu có 4 hàng ô lát và 3.081 cột ô lát, chỉ có hai pha, pha thứ hai
  dùng 11 trong 16 vị trí. Mỗi lớp tái sử dụng một ô lát bao nhiêu lần?
- Lớp nhỏ khởi chạy 64 lượt mở cuộn và 64 lượt GEMM. Mỗi GEMM có một hàng
  và bảy cột ô lát.
- Mở cuộn tính vài phép chia số nguyên và lấy dư cho mỗi phần tử được ghi.
  NVIDIA nêu chi phí tới 20 lệnh. AMD cho biết phép chia tốn nhiều chu kỳ hơn
  phép nhân. Nguồn của Apple là bài nói năm 2016
  (`notes/today/ch19-facts.md` A8, B5, C6). Kernel trực tiếp tính một phép chia
  và một phép lấy dư mỗi luồng, rồi C × K × K phép nhân–cộng.
- Phần mở cuộn trong lời giải giao mỗi luồng một phần tử B^T theo đúng thứ tự
  lưu của B^T. Các luồng kề nhau ghi các float liền nhau và đọc X theo một
  hàng của mảnh. Nếu đánh số luồng theo v, các lượt đọc X liền nhau và các
  lượt ghi B^T cách nhau C × K × K vị trí. Muốn hai chiều truy cập cùng liền
  nhau thì cần trung chuyển qua bộ nhớ dùng chung. Bạn đã chọn cách nào?
- Backend CUDA và HIP của llama.cpp chuyển lớp có `IC * KW * KH < 64` và
  `OW * OH < 512` sang kernel trực tiếp thay vì GEMM ngầm định
  (`notes/today/ch19-facts.md` D1). Điều kiện đó chọn lớp nào trong năm lớp?
  Ngưỡng phản ánh kernel và phần cứng mà llama.cpp nhắm tới.

Phép đo in thời gian theo ms và thông lượng GFLOP/s (2 N M C K² P chia cho
thời gian) cho ba đường chạy, thời gian của các lượt mở cuộn và các lượt GEMM
riêng, phần thời gian cho mở cuộn và tỉ số của mở cuộn + GEMM so với trực tiếp.
Kết quả ghi phiên bản GEMM đã dùng. Trên Metal, nó in kích thước vùng nhớ tạm
bên cạnh `maxBufferLength`. Đây là số đo từ máy của bạn. Trang lab đối chiếu
ba dự đoán với các số đo đó.

## Mở rộng

- **Một GEMM mỗi mẫu.** Mở cuộn cả lô thành ma trận C·K·K × N·P cho một GEMM
  lớn, nhưng kết quả là M × N × P (CNHW) và cần hoán vị sang NCHW. llama.cpp
  tạo bản sao theo bố trí mới. Đường CUDA chậm của PyTorch duyệt từng mẫu như
  lab này (`notes/today/ch19-facts.md` D2, D4, E2).
- **Lưu B^T.** Mỗi pixel đầu ra có một hàng, khớp bố trí trọng số (out, in)
  của `launchLinear`. Hàm cũ `cudnnIm2Col`, CUTLASS và `ggml_im2col` của
  llama.cpp cũng dùng hướng này (A4, A7, D2).
- **K = 1.** B chính là X nhìn dưới dạng C × H·W, nên mở cuộn chỉ chuyển vị.
  llama.cpp, MLX và PyTorch đều bỏ bước này và chạy GEMM trực tiếp trên X
  (D1, D3, D4).
- Khi so với `torch.nn.functional.conv2d` trên GPU NVIDIA, phép tính float32
  có thể chạy bằng TF32 nếu tùy chọn này đang bật. Hãy in thiết lập và so
  sánh với dung sai (A6).
