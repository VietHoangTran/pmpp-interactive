# Lab X2.1 · GEMV với trọng số int8 để giải mã ở batch 1

Mô-đun X2 mở rộng mục A.5 của phụ lục A (trang 593). Định dạng nhỏ hơn đọc ít byte hơn
trên mỗi phép toán, nhờ đó tăng cường độ tính toán. Bài này cũng dựa trên phân tích ở
chương 15 và phép gather của lab 22.1. Thông tin về nhà cung cấp và dự án được đối chiếu
trong `notes/today/x2-facts.md` ngày 2026-11-20.

Khi giải mã, mỗi lớp tuyến tính là một phép nhân ma trận với vector. Chi phí chủ yếu đến
từ việc đọc W một lượt (lab 22.1), nên ta tìm cách lưu W bằng ít byte hơn. Lab dùng Q8_0
của llama.cpp. Mỗi khối 32 trọng số lưu một mã int8 cho từng trọng số và dùng chung một
hệ số tỉ lệ FP16 (x2-facts D1).

```
Y[b][j] = sum over k of X[b][k] * d[j][k / 32] * q[j][k]      1 <= batch <= 8, in % 32 == 0
```

- **Quy tắc lượng tử hóa của llama.cpp** (`quantize_row_q8_0_ref`). Với mỗi khối,
  `d = amax / 127` và mã là `roundf(w / d)`. Điểm giữa làm tròn ra xa 0. Mã được tính bằng
  d dạng float trước khi làm tròn d sang FP16 để lưu. Trình kiểm thử gọi quy tắc trong
  `labs/x2/shared/qformat.h`.
- **Bố cục của lab.** Mã int8 nằm trong mảng `Wq [out x in]`. Hệ số nằm trong mảng
  `Wd [out x in/32]` dưới dạng mẫu bit FP16 trong `uint16_t`. MLX cũng lưu hệ số riêng khỏi
  trọng số đã đóng gói (D5). Trong `block_q8_0` của llama.cpp, hệ số 2 byte và 32 mã xen kẽ
  giữa các khối, tổng cộng 34 byte mỗi khối, nên mã chỉ căn 2 byte (A5). Khi tách thành hai
  mảng, mỗi hàng mã bắt đầu ở bội số của 32 byte. Có thể đọc bốn mã bằng một từ 32 bit.
- **Byte mỗi trọng số.** Q8_0 dùng 1 + 2/32 = 1,0625 byte, so với 4 byte của FP32 (E1).

## Phần bạn triển khai

1. Trong `work/kernel.cu`, viết `codeOf`, `gemvQ8_0Kernel` và `launchGemvQ8_0`.
   Cách phân công theo gather ở lab 22.1.
   - Mỗi warp phụ trách một đầu ra j, và mỗi block có `WARPS_PER_BLOCK` = 4 warp.
   - Các lane đi dọc hàng j cùng nhau. Mỗi lane nạp 4 mã bằng một từ 32 bit.
   - Mỗi hàng trong batch có một tổng riêng trong thanh ghi.
   - Gộp bốn tích của mỗi từ rồi nhân một lần với hệ số của khối.
   - Dùng `warpSum` để giảm trên toàn warp rồi để lane 0 ghi `Y[b][j]`.

   Lấy độ rộng warp từ thiết bị. Số 32 dùng để chỉ kích thước khối `QK8_0`.
2. `codeOf` chuyển byte i trong một từ trở lại thành mã có dấu. Dùng phép toán số nguyên
   để kết quả không phụ thuộc cách trình biên dịch chuyển giá trị ngoài miền sang
   `int8_t`.
3. Trong `work/kernel.metal`, viết `gemv_q8_0` theo cùng cách, với mã dạng `char4` và hệ
   số dạng `half`. Trong `work/launch.mm`, viết phần dispatch của `encodeGemvQ8_0`.
4. Ghi lại dự đoán theo mục bên dưới rồi chạy benchmark.

## Các tệp

- `work/kernel.cu` dùng cho CUDA, HIP và các trình giả lập. Bạn viết `codeOf`,
  `gemvQ8_0Kernel` và `launchGemvQ8_0`. Đã có `warpSum` với kiểu mặt nạ lane riêng,
  `deviceWarpSize` và `halfBitsToFloat` từ `labs/x2/shared/qformat.h`. `warpSum` là
  `static` vì lời giải lab 22.1 liên kết cùng tệp và có hàm riêng.
- `work/kernel.metal`. Bạn viết `gemv_q8_0`.
- `work/launch.mm`. Bạn viết phần dispatch trong `encodeGemvQ8_0`. Phần gắn buffer đã có.
- `main.cpp` chứa trình kiểm thử và bản tham chiếu CPU. Bạn có thể dùng nguyên tệp này.
- `labs/x2/shared/qformat.h`, dùng chung với lab X2.2, có `BlockQ4_0`, `floatToHalfBits`
  (làm tròn đến giá trị gần nhất, hòa thì chọn số chẵn), `halfBitsToFloat` (dùng phép toán
  số nguyên và lũy thừa của 2, nên không cần kiểu `__half`), `quantizeRowQ8_0Ref`,
  `quantizeRowQ4_0Ref`, `dequantizeRowQ8_0` và `dequantizeRowQ4_0`, đều dùng vòng lặp.
- `labs/x2/shared/qfixture.h` chứa các khối mẫu tính bằng tay để trình kiểm thử kiểm tra
  bộ lượng tử hóa trước.
- `CMakeLists.txt` liên kết lời giải tham chiếu của lab 22.1 (`launchGemvGather`,
  `encodeGemvGather`) làm mốc FP32.

Giữ nguyên chữ ký hàm vì lab X2.4 liên kết trực tiếp với chúng.

```cpp
void launchGemvQ8_0(const float* X, const int8_t* Wq, const uint16_t* Wd, float* Y,
                    int batch, int in, int out);
// Metal: kernel gemv_q8_0. Buffers: X 0 (float4), Wq 1 (char4), Wd 2 (half), Y 3,
//        batch 4, in 5, out 6.
void encodeGemvQ8_0(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p,
                    id<MTLBuffer> X, id<MTLBuffer> Wq, id<MTLBuffer> Wd, id<MTLBuffer> Y,
                    uint32_t batch, uint32_t in, uint32_t out);
```

`encodeGemvQ8_0` ghi lệnh vào encoder được truyền vào và không tự gửi lệnh đi.

## Lệnh chạy

- Kiểm thử bằng `python3 labs/pmpp.py run X2.1 --backend emu`, sau đó chạy
  `python3 labs/pmpp.py run X2.1` trên GPU của bạn.
- Đo hiệu năng bằng `python3 labs/pmpp.py run X2.1 --bench` trên thiết bị thật.
- Thêm `--solution` để chạy lời giải tham chiếu. Để làm lại từ đầu, dùng
  `python3 labs/pmpp.py reset X2.1 --yes`.

## Các phép kiểm thử

- **Kiểm tra phần có sẵn trước.**
  - `floatToHalfBits` được kiểm tra với các giá trị tính bằng tay, gồm trường hợp hòa chọn
    số chẵn, số hữu hạn FP16 lớn nhất, tràn thành vô cực, số dưới chuẩn và 1/127. Sau đó,
    cả 65.536 mẫu bit FP16 đi qua `halfBitsToFloat` và được chuyển ngược trở lại.
  - `quantizeRowQ8_0Ref` được kiểm tra với khối tính bằng tay trong `qfixture.h`. Độ lớn
    lớn nhất là 127/32 nên d đúng bằng 1/32 (FP16 `0x2800`). Mã có hai trường hợp hòa
    2,5 và −2,5, được `roundf` làm tròn thành 3 và −3. Một khối toàn số 0 phải cho d = 0 và
    toàn bộ mã bằng 0.

  Kiểm thử mô phỏng trong bài học cũng dùng những khối mẫu này.
- **Kích thước (batch, in, out).** (1, 32, 1), (1, 64, 5), (2, 96, 7), (3, 256, 64),
  (8, 512, 130), (5, 4096, 3). Trên GPU còn thử (1, 4096, 4096), (8, 4096, 4096),
  (4, 14336, 4096), (1, 4096, 14336) và (8, 1024, 4099).
- **Trọng số.**
  - Khối i của hàng j được nhân với 2^((3j + 5i) mod 25 - 12), nằm giữa 2^-12 và 2^12.
    Các khối kề nhau khác nhau ít nhất 32 lần (2^5, hoặc 2^20 ở chỗ phép lấy dư quay vòng),
    nên lấy nhầm hệ số của khối khác sẽ làm sai kết quả.
  - Mỗi khối chứa cả đỉnh dương và đỉnh âm, vì vậy luôn có mã 127 và −127.
  - Khi out >= 3, có một hàng toàn số 0 (d = 0).
  - Các hệ số nhỏ nhất là số dưới chuẩn FP16 mà `halfBitsToFloat` phải giải mã được.
- **Kích thước vùng nhớ chính xác.** X, Wq và Wd được cấp đúng số byte cần dùng. Trên
  `emu`, AddressSanitizer sẽ chỉ dòng đọc vượt cuối bất kỳ mảng nào.
- **Kiểm tra Y hai lần.** Y khởi tạo là NaN, nên phần tử bị bỏ sót sẽ làm kiểm thử thất bại.
  Sau Y có một vùng giá trị canh gác cần được giữ nguyên. Mỗi trường hợp gọi kernel hai
  lần mà không đặt lại Y.
- **Đối chiếu kết quả.** So sánh với `y = x dequant(W)^T` tính bằng double trên CPU, dùng
  chính các hệ số FP16 mà kernel đọc. Dung sai cho từng đầu ra là 1e-4 × (1 + tổng |x w|).
  Kernel cộng theo thứ tự khác và Metal mặc định không dùng số học IEEE nghiêm ngặt, nên
  không yêu cầu khớp từng bit.

## Mỗi backend phát hiện được gì?

- **`emu`** chạy mỗi lần một luồng với AddressSanitizer. Nó phát hiện chỉ số sai, hệ số
  nhầm khối, byte chưa mở rộng dấu, lượt đọc vượt Wq hoặc Wd và lane bỏ qua phép giảm.
  Kernel không có cập nhật chung nên không cần bản dựng `race`.
- **Metal** kiểm tra các kết quả tương tự trên GPU của bạn. Mã được đọc bằng `char4` và hệ
  số bằng `half`. Các lỗi trong `codeOf` hoặc `halfBitsToFloat` thuộc tệp dành cho họ CUDA
  và được `emu` kiểm tra.
- **Wavefront 64 lane cần kiểm tra từ mã.** Các trình giả lập mô phỏng warp 32 lane, còn
  Metal báo độ rộng của thiết bị. Hãy xác nhận mã dùng `warpSize` cho bước nhảy và chỉ
  dùng 32 với ý nghĩa kích thước khối `QK8_0`.

## Khác biệt giữa các backend

- **Tích vô hướng dùng float.** Kích hoạt dạng float nên vòng lặp nhân cộng bằng float trên
  các mã đã đổi kiểu. Lab không dùng `__dp4a`.
  - CUDA có `__dp4a` từ sm_61 (A2). HIP dùng `amd_mixed_dot` và các hàm dựng sẵn theo
    từng đích (B1, B2).
  - Metal không có tích vô hướng số nguyên ở cấp luồng (C1).
  - llama.cpp trên CUDA và HIP lượng tử hóa kích hoạt về int8 mỗi token để dùng tích vô
    hướng số nguyên (D3).
  - llama.cpp trên Metal giữ kích hoạt ở float, giống lab này (D4).
- **Hệ số FP16.** CUDA và HIP lấy `__half2float` từ hai header khác nhau (bảng trong
  x2-facts). Vì vậy, tệp `.cu` giữ mẫu bit trong `uint16_t` rồi giải mã bằng
  `halfBitsToFloat` mà không cần hai header đó. Trình giả lập và stub front-end đã mô
  phỏng `__half`, nhưng lab không phụ thuộc vào kiểu này. Metal có sẵn `half`.
- **Căn chỉnh.** `char4` dài 4 byte và căn 4 byte trên CUDA (A5) và Metal (infra-facts C9).
  Đó là lý do mã nằm trong mảng riêng. Lab X2.2 đọc thẳng các khối 18 byte của llama.cpp,
  nơi không thể giả định căn như vậy.
- **`dot(half4, half4)` trả về `half`** trong MSL (C1). Đây là bộ tích lũy hẹp mà phụ lục A
  cảnh báo. Kernel Metal chuyển sang `float4` trước.
- **HIP** chưa được biên dịch hoặc chạy kiểm chứng trong lab này.

## Dự đoán trước khi đo

Hãy ghi lại hai dự đoán.

1. Q8_0 nhanh hơn F32 bao nhiêu lần ở batch 1 trên lớp 4096 → 4096? Nếu chỉ xét băng thông,
   giới hạn là tỉ lệ byte lưu, 4 / 1,0625 ≈ 3,76. Số đo có thể khác dự đoán này.
2. Mức tăng tốc ở batch 8 lớn hơn hay nhỏ hơn batch 1, và vì sao? Xét hai yếu tố.
   - Số byte kích hoạt tăng theo batch và giống nhau ở cả hai định dạng.
   - Mỗi trọng số chỉ đổi mã sang float và áp hệ số một lần, rồi dùng chung cho 8 hàng.

## Đọc kết quả

- **Các lớp.** 4096 → 4096, 4096 → 14336 (phép chiếu tăng chiều trong MLP) và 14336 → 4096
  (phép chiếu giảm chiều). Hai kích thước cuối do lab chọn. Batch lần lượt là 1, 4 và 8.
- **Các kernel.** `gather` là bản F32 từ lời giải lab 22.1, còn `q8_0` là kernel của bạn.
  Hai kernel chạy luân phiên, một vòng không tính giờ rồi năm vòng có tính giờ. Mỗi kernel
  lấy thời gian tốt nhất.
- **Các bản sao W.** Trong mỗi lượt gửi lệnh được đo, kernel chạy một lần trên từng bản sao.
  Mọi bản sao của một định dạng chiếm tổng cộng ít nhất 256 MB như ở lab 22.1. Vì vậy mỗi
  lần chạy đọc bản trọng số khác lần liền trước. Phần đầu kết quả của mỗi lớp ghi số bản
  sao. `time (us)` là thời gian mỗi lần gọi. CUDA và HIP dùng đồng hồ host, còn Metal dùng
  thời điểm GPU bắt đầu và kết thúc command buffer.
- **`W GB/s`** là số byte lưu của định dạng (Q8_0 gồm mã và hệ số) chia thời gian. Hệ thống
  bộ nhớ có thể truyền thêm dữ liệu ngoài phần này. Trang lab đối chiếu chỉ số với băng
  thông đo ở lab 5.1, tức giới hạn tốc độ của phép nhân ma trận với vector.
- **`vs F32`** lấy thời gian của F32 chia cho thời gian của kernel đang xét.
- **Các hàng báo cáo.** `qgemv` có `{kernel, format, batch, in, out, seconds, weight_bytes,
  weight_gb_per_s, speedup_vs_f32}`.

Đối chiếu số đo với dự đoán. Mức tăng tốc thấp hay cao hơn tỉ lệ byte ở trường hợp nào?
Hai kernel còn khác ở cách đọc X: kernel này đọc bốn float một lần, còn lab 22.1 đọc từng
float. Số đo phản ánh thiết bị và các kích thước đã chạy.

## Mở rộng

- **Kích hoạt số nguyên như nhánh CUDA của llama.cpp** (x2-facts D3). Lượng tử hóa mỗi nhóm
  32 kích hoạt thành int8, có hệ số riêng, một lần mỗi token. Tích vô hướng dùng số nguyên
  rồi nhân hệ số bằng float một lần mỗi khối. Trên CUDA, thử `__dp4a` sau điều kiện `#if`
  (A2). Giữ nhánh dự phòng bốn phép nhân vì trình giả lập và stub chưa khai báo hàm này.
  Đo cả chi phí lượt xử lý thêm lẫn phần thời gian tiết kiệm được.
- **Bố cục gốc của llama.cpp.** Đọc `block_q8_0` dài 34 byte với dữ liệu xen kẽ. Lượt nạp
  chỉ căn 2 byte (A5), nên đọc mã theo từ 16 bit như lab X2.2. Đo lại để biết tách mã và
  hệ số cải thiện hiệu năng bao nhiêu.
